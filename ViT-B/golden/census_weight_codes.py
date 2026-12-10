# census_weight_codes.py -- how often does an INT8 weight quantizer produce the code -128, and how many weight
# PAIRS of the array trigger the 8-bit-operand alias?
# usage: python3 census_weight_codes.py <ViT-B/16 augreg npz> <DeiT-S .pth> <Hugging Face cache dir of deit-tiny> <out.json>
#        (run_census_weight_codes.sh fills in the default cache paths)
# Static weights only (no images, CPU). Pairs = adjacent OUTPUT channels (2j, 2j+1) for the same input k, as in the
# array and in int_model.py neg128_pairs: trigger = (w[2j,k] == -128) & (w[2j+1,k] < 0).
# Quantizers (all symmetric INT8, zero point 0, as the engine needs):
#   fqvit_pc : (true division on CPU) per output channel, s = max|w| / 127.5, round half to even, clamp [-128,127]
#              (FQ-ViT minmax/uniform, channel_wise; = PyTorch per_channel_symmetric qint8 observer -- checked below)
#   fqvit_pc_gpu : the same with s = max|w| * fl(1/127.5), as on the GPU (= deployed calibration)
#   pt_pt    : the same rule per TENSOR (torch per_tensor_symmetric qint8)
#   r127_pc  : per output channel, s = max|w| / 127, clamp [-127,127] (restricted range: -128 impossible)
# Anchor: the paper's 6,969 codes / 1,829 pairs (Sec. III-B, GFOLD=0) are reproduced EXACTLY with calib_ViT-B.pt's scales;
# fqvit_pc_gpu gives 6,970 / 1,829 (2 of 50 scale tensors differ by an ulp). The -128 count of this convention is a
# floating-point tie: the most negative weight of a channel lands exactly on -127.5, and the last bit of the scale decides.
import os, sys, json, numpy as np, torch

def q_sym(W, per_channel, div, lo, recip=False):
    a = W.abs().amax(dim=1, keepdim=True) if per_channel else W.abs().amax().reshape(1, 1)
    #  recip: s = a * fl(1/div), as PyTorch on CUDA evaluates "tensor / python float" (reproduces the deployed
    #  model's calibration scales: 48/50 tensors bit-equal, ViT-B 6,969 codes / 1,829 pairs = paper)
    s = (a * torch.tensor(1.0 / div, dtype=a.dtype)) if recip else (a / div)
    s = s.clamp(min=1e-12)
    return torch.clamp(torch.round(W / s), lo, 127)

def census(W):                       # W [out, in] float32 (as FQ-ViT computes it)
    out = {}
    for name, pc, div, lo, rc in (("fqvit_pc", True, 127.5, -128, False), ("fqvit_pc_gpu", True, 127.5, -128, True),
                                  ("pt_pt", False, 127.5, -128, False), ("r127_pc", True, 127.0, -127, False)):
        Q = q_sym(W, pc, div, lo, rc)
        n = (Q.shape[0] // 2) * 2
        w1, w2 = Q[0:n:2], Q[1:n:2]
        out[name] = (int((Q == -128).sum()), int(((w1 == -128) & (w2 < 0)).sum()))
    return out

def vitb(npz):
    z = np.load(npz); L = []
    t = lambda k: torch.from_numpy(z[k].astype(np.float32))
    L.append(("patch", t("embedding/kernel").permute(3, 2, 0, 1).reshape(768, -1)))          # conv [768,3,16,16] -> [out, in]
    for i in range(12):
        p = f"Transformer/encoderblock_{i}/"
        a = p + "MultiHeadDotProductAttention_1/"
        qkv = torch.cat([t(a + x + "/kernel").reshape(768, 768) for x in ("query", "key", "value")], 1)   # [in, 2304]
        L.append((f"L{i:02d}_qkv", qkv.T))
        L.append((f"L{i:02d}_proj", t(a + "out/kernel").reshape(768, 768).T))
        L.append((f"L{i:02d}_fc1", t(p + "MlpBlock_3/Dense_0/kernel").T))
        L.append((f"L{i:02d}_fc2", t(p + "MlpBlock_3/Dense_1/kernel").T))
    L.append(("head", t("head/kernel").T))
    return L

def timm_sd(sd):
    L = []
    for k, v in sd.items():
        if k.endswith(".weight") and v.dim() >= 2 and "norm" not in k and "pos_embed" not in k and "cls_token" not in k:
            L.append((k, v.float().reshape(v.shape[0], -1)))
    return L

def hf_sd(path):
    from safetensors.torch import load_file
    import glob
    f = glob.glob(path + "/snapshots/*/model.safetensors")
    if f:
        sd = load_file(f[0])
    else:
        sd = torch.load(glob.glob(path + "/snapshots/*/pytorch_model.bin")[0], map_location="cpu", weights_only=True)
    return [(k, v.float().reshape(v.shape[0], -1)) for k, v in sd.items()
            if k.endswith(".weight") and v.dim() >= 2 and "layernorm" not in k and "embeddings.position" not in k]

def cls(name):
    for c in ("patch", "qkv", "query", "key", "value", "proj", "attention.output", "fc1", "intermediate", "fc2", "output.dense", "head", "classifier"):
        if c in name:
            return {"query": "qkv", "key": "qkv", "value": "qkv", "attention.output": "proj", "intermediate": "fc1",
                    "output.dense": "fc2", "classifier": "head"}.get(c, c)
    return "other"

def run(model, L):
    tot = {}; per = {}; nw = 0
    for name, W in L:
        r = census(W); nw += W.numel(); c = cls(name)
        for q, (n, t) in r.items():
            a = tot.setdefault(q, [0, 0]); a[0] += n; a[1] += t
            b = per.setdefault(q, {}).setdefault(c, [0, 0]); b[0] += n; b[1] += t
    print(f"== {model}: {len(L)} weight tensors, {nw:,} weights")
    for q in tot:
        print(f"   {q:9s} -128 codes={tot[q][0]:7,d}  trigger pairs={tot[q][1]:6,d}   by class " +
              ", ".join(f"{c} {v[0]}/{v[1]}" for c, v in per[q].items()))
    return {"weights": nw, "total": tot, "by_class": per}

if __name__ == "__main__":
    torch.set_num_threads(2)
    # the fqvit_pc rule = the PyTorch per-channel symmetric qint8 observer (scale check on a random matrix)
    from torch.ao.quantization.observer import PerChannelMinMaxObserver
    X = torch.randn(64, 300, dtype=torch.float32)
    ob = PerChannelMinMaxObserver(ch_axis=0, dtype=torch.qint8, qscheme=torch.per_channel_symmetric); ob(X)
    s_pt, _ = ob.calculate_qparams()
    s_us = X.abs().amax(1) / 127.5
    print(f"CHECK torch per_channel_symmetric scale vs max|w|/127.5: max rel diff {float(((s_pt - s_us) / s_us).abs().max()):.2e}")
    res = {}
    H = os.environ.get("CACHE_ROOT", os.path.expanduser("~/.cache"))  # torch hub / huggingface caches
    res["ViT-B"] = run("ViT-B/16 (augreg in21k->in1k, the paper's model)", vitb(sys.argv[1]))
    sd = torch.load(sys.argv[2], map_location="cpu", weights_only=True); sd = sd.get("model", sd)
    res["DeiT-S"] = run("DeiT-S", timm_sd(sd))
    try:
        res["DeiT-Ti"] = run("DeiT-Ti (HF)", hf_sd(sys.argv[3]))
    except Exception as e:
        print("DeiT-Ti skipped:", e)
    a = res["ViT-B"]["total"]["fqvit_pc_gpu"]
    print(f"ANCHOR ViT-B fqvit_pc_gpu: codes {a[0]} (paper 6,969 with the calibration file's own scales), trigger pairs {a[1]} (paper 1,829)")
    json.dump(res, open(sys.argv[4], "w"), indent=1)
    print("CENSUS_DONE")
