#!/usr/bin/env python3
# m3vit_float.py -- float reference of the M3ViT encoder that Edge-MoE runs on the ZCU102, built from the
# released float32 weights (github.com/sharc-lab/Edge-MoE, weights/; folder given by env M3VIT_W).
# Structure read from the Edge-MoE HLS (src/ViT_compute.cpp, moe.cpp, linear.cpp, conv.cpp, include/model.hpp):
#   input 3 x 128 x 256 in [0,1) (ap_ufixed<8,0>, no normalization), patch 16 -> 8 x 16 = 128 patches + CLS = 129 tokens.
#   CLS row = pos_embed[0] only (no cls parameter); patch rows = conv16(x) + bias + pos_embed[1:].
#   12 pre-norm layers, D 192, 3 heads of 64, scale 0.125, LN eps 1e-6.
#   even layers: MLP 192->768->192 GELU.  odd layers: MoE, 16 experts 192->384->192 GELU, gate w_gate[16][192] (task t, no bias)
#   on the LN2 output, softmax over the 16 scores, top-2 by score, expert output (incl. b2) * its softmax score, summed.
#   output = x after layer 11 (no final norm) = weights/l11_x_post_moe.float32.bin (129 x 192) for weights/image.float32.bin.
# Usage: python m3vit_float.py [--task 0] [--gate-norm all|top2] [--gelu erf|tanh]  -> compares with the reference.
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F

W = os.environ.get("M3VIT_W", "m3vit_weights")
D, H, DH, L, E, K, EH, MH = 192, 3, 64, 12, 16, 2, 384, 768
IMG_H, IMG_W, P = 128, 256, 16
NTOK = (IMG_H // P) * (IMG_W // P) + 1   # 129


def ld(name, shape):
    a = np.fromfile(os.path.join(W, name + ".float32.bin"), dtype=np.float32)
    assert a.size == int(np.prod(shape)), (name, a.size, shape)
    return torch.from_numpy(a.reshape(shape).copy())


def load_weights(task=0):
    w = {"pe_w": ld("patch_embed_weight", (D, 3, P, P)), "pe_b": ld("patch_embed_bias", (D,)),
         "pos": ld("pos_embed", (NTOK, D)), "layers": []}
    for l in range(L):
        d = {"n1w": ld(f"l{l}_norm1_weight", (D,)), "n1b": ld(f"l{l}_norm1_bias", (D,)),
             "n2w": ld(f"l{l}_norm2_weight", (D,)), "n2b": ld(f"l{l}_norm2_bias", (D,)),
             "qkv_w": ld(f"l{l}_qkv_weight", (3 * D, D)), "qkv_b": ld(f"l{l}_qkv_bias", (3 * D,)),
             "proj_w": ld(f"l{l}_attn_proj_weight", (D, D)), "proj_b": ld(f"l{l}_attn_proj_bias", (D,))}
        if l % 2 == 0:
            d.update(fc1_w=ld(f"l{l}_fc1_weight", (MH, D)), fc1_b=ld(f"l{l}_fc1_bias", (MH,)),
                     fc2_w=ld(f"l{l}_fc2_weight", (D, MH)), fc2_b=ld(f"l{l}_fc2_bias", (D,)))
        else:
            d.update(e1_w=ld(f"l{l}_htoh4_weight", (E, EH, D)), e1_b=ld(f"l{l}_htoh4_bias", (E, EH)),
                     e2_w=ld(f"l{l}_h4toh_weight", (E, D, EH)), e2_b=ld(f"l{l}_h4toh_bias", (E, D)),
                     gate=ld(f"l{l}_w_gate_T_task{task}", (E, D)))
        w["layers"].append(d)
    return w


def gelu(x, kind):
    return F.gelu(x, approximate="tanh" if kind == "tanh" else "none")


def route(z, gate, gate_norm="all"):
    """z [N, D] (LN2 output) -> top-2 expert indices [N, K] and weights [N, K]."""
    s = z @ gate.t()                                   # [N, 16]
    top_v, top_i = torch.topk(s, K, dim=-1)            # descending by score
    if gate_norm == "all":
        wts = torch.softmax(s, dim=-1).gather(-1, top_i)
    else:
        wts = torch.softmax(top_v, dim=-1)
    return top_i, wts, s


def forward(img, w, gate_norm="all", gelu_kind="erf", trace=None):
    """img [3, 128, 256] float in [0,1) -> x [129, 192] after layer 11."""
    pe = F.conv2d(img[None], w["pe_w"], w["pe_b"], stride=P)[0]          # [192, 8, 16]
    x = torch.cat([torch.zeros(1, D), pe.flatten(1).t()], 0) + w["pos"]  # [129, 192]
    for l, d in enumerate(w["layers"]):
        z = F.layer_norm(x, (D,), d["n1w"], d["n1b"], eps=1e-6)
        qkv = z @ d["qkv_w"].t() + d["qkv_b"]
        q, k, v = qkv.split(D, -1)
        q, k, v = (t.reshape(NTOK, H, DH).transpose(0, 1) for t in (q, k, v))
        a = torch.softmax(q @ k.transpose(-1, -2) * 0.125, -1)
        o = (a @ v).transpose(0, 1).reshape(NTOK, D)
        x = x + o @ d["proj_w"].t() + d["proj_b"]
        z = F.layer_norm(x, (D,), d["n2w"], d["n2b"], eps=1e-6)
        if l % 2 == 0:
            y = gelu(z @ d["fc1_w"].t() + d["fc1_b"], gelu_kind) @ d["fc2_w"].t() + d["fc2_b"]
        else:
            ti, tw, s = route(z, d["gate"], gate_norm)
            y = torch.zeros_like(x)
            for e in range(E):
                rows, slot = (ti == e).nonzero(as_tuple=True)
                if rows.numel() == 0:
                    continue
                h = gelu(z[rows] @ d["e1_w"][e].t() + d["e1_b"][e], gelu_kind)
                y[rows] += tw[rows, slot, None] * (h @ d["e2_w"][e].t() + d["e2_b"][e])
            if trace is not None:
                trace.append((l, ti.clone(), tw.clone(), s.clone()))
        x = x + y
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--gate-norm", default="all", choices=["all", "top2"])
    ap.add_argument("--gelu", default="erf", choices=["erf", "tanh"])
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    w = load_weights(a.task)
    img = ld("image", (3, IMG_H, IMG_W))
    ref = ld("l11_x_post_moe", (NTOK, D))
    x = forward(img, w, a.gate_norm, a.gelu)
    err = x - ref
    cos = F.cosine_similarity(x.flatten(), ref.flatten(), dim=0).item()
    print(f"task {a.task} gate_norm {a.gate_norm} gelu {a.gelu}: MSE {err.pow(2).mean():.3e}  MAE {err.abs().mean():.3e}  "
          f"max|err| {err.abs().max():.3e}  ref|mean| {ref.abs().mean():.3f}  cos {cos:.6f}")


if __name__ == "__main__":
    main()
