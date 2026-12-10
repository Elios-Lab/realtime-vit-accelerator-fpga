# m3vit_model.py -- the Edge-MoE M3ViT encoder as an FQ-ViT VisionTransformer, so that the integer flow of the ViT
# designs (int_model.py) calibrates and evaluates it with the same arithmetic.
#   img (128, 256), patch 16 -> 129 tokens, D 192, 3 heads, 12 layers, LN eps 1e-6, GELU tanh (m3vit_float.py: closest to
#   the released reference, cos 0.99997), even layers dense MLP 768, odd layers MoEMlp (16 experts 384, top-2, task-0 gate).
#   Input: the model is fed the ViT "normalized" image (x - 0.5) / 0.5 so that the integer front (u8 pixels, 127.5 offset)
#   is unchanged. M3ViT itself takes x in [0,1] without normalization -> folded into the patch embedding:
#   W' = W / 2, b' = b + 0.5 * sum(W)  (exact in float: W'(2x-1) + b' = Wx + b).
#   CLS token = 0 (Edge-MoE: row 0 = pos_embed[0]); final norm and head exist (FQ-ViT class) but are not used.
import os
from functools import partial
import torch
from torch import nn
from models.vit_quant import VisionTransformer
from models.ptq import QIntLayerNorm, QLinear, QAct
from m3vit_float import load_weights, D, E, EH, K


def _ql(cfg, i, o, bias=True, quant=False, calibrate=False):
    return QLinear(i, o, bias=bias, quant=quant, calibrate=calibrate, bit_type=cfg.BIT_TYPE_W,
                   calibration_mode=cfg.CALIBRATION_MODE_W, observer_str=cfg.OBSERVER_W, quantizer_str=cfg.QUANTIZER_W)


def _qa(cfg, quant=False, calibrate=False):
    return QAct(quant=quant, calibrate=calibrate, bit_type=cfg.BIT_TYPE_A, calibration_mode=cfg.CALIBRATION_MODE_A,
                observer_str=cfg.OBSERVER_A, quantizer_str=cfg.QUANTIZER_A)


class Expert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = _ql(cfg, D, EH)
        self.act = nn.GELU(approximate="tanh")
        self.qact1 = _qa(cfg)                    # GELU output codes (per expert)
        self.fc2 = _ql(cfg, EH, D)


class MoEMlp(nn.Module):
    """top-2 of 16 experts; gate on the LN2 output; softmax over all 16 scores, top-2 weights (Edge-MoE moe.cpp)."""
    is_moe = True

    def __init__(self, cfg):
        super().__init__()
        self.gate = _ql(cfg, D, E, bias=False)
        self.experts = nn.ModuleList([Expert(cfg) for _ in range(E)])
        self.qact2 = _qa(cfg)                    # expert outputs (shared by the 16 experts of the layer)
        self.qact3 = _qa(cfg)                    # combined MoE output (-> residual)
        self.counts = torch.zeros(E, dtype=torch.long)

    def forward(self, x):                        # x [B, N, D] on the LN2 (block.qact3) grid
        s = self.gate(x)
        top_v, top_i = torch.topk(s, K, dim=-1)
        w = torch.softmax(s, dim=-1).gather(-1, top_i)
        y = torch.zeros_like(x)
        xf = x.reshape(-1, D); yf = y.view(-1, D); ti = top_i.reshape(-1, K); tw = w.reshape(-1, K)
        for e, ex in enumerate(self.experts):
            rows, slot = (ti == e).nonzero(as_tuple=True)
            if rows.numel() == 0:
                # calibration: an expert without tokens in the LAST batch still needs its weight quantizers
                # (QLinear sets them on its last-calibrate call) and its GELU-output quantizer from the batches seen
                if ex.fc1.calibrate and ex.fc1.last_calibrate:
                    ex.fc2(ex.fc1(xf[:0]))
                    if getattr(ex.qact1.quantizer.observer, "max_val", None) is not None:
                        ex.qact1.quantizer.update_quantization_params(None)
                continue
            self.counts[e] += rows.numel()
            o = ex.fc2(ex.qact1(ex.act(ex.fc1(xf[rows]))))
            o = self.qact2(o)
            yf.index_add_(0, rows, tw[rows, slot, None] * o)
        return self.qact3(y)


def m3vit_encoder(pretrained=True, quant=False, calibrate=False, cfg=None, task=0, **kw):
    model = VisionTransformer(img_size=(128, 256), patch_size=16, embed_dim=D, depth=12, num_heads=3, mlp_ratio=4,
                              qkv_bias=True, num_classes=1000, norm_layer=partial(QIntLayerNorm, eps=1e-6),
                              quant=quant, calibrate=calibrate, input_quant=False, cfg=cfg, **kw)
    for li, blk in enumerate(model.blocks):
        if li % 2 == 1:
            blk.mlp = MoEMlp(cfg)
        else:
            blk.mlp.act = nn.GELU(approximate="tanh")
    if pretrained:
        w = load_weights(task)
        with torch.no_grad():
            pw = w["pe_w"].double()
            model.patch_embed.proj.weight.copy_((pw / 2).float())
            model.patch_embed.proj.bias.copy_((w["pe_b"].double() + 0.5 * pw.sum((1, 2, 3))).float())
            model.cls_token.zero_()
            model.pos_embed.copy_(w["pos"][None])
            for li, (blk, d) in enumerate(zip(model.blocks, w["layers"])):
                blk.norm1.weight.copy_(d["n1w"]); blk.norm1.bias.copy_(d["n1b"])
                blk.norm2.weight.copy_(d["n2w"]); blk.norm2.bias.copy_(d["n2b"])
                blk.attn.qkv.weight.copy_(d["qkv_w"]); blk.attn.qkv.bias.copy_(d["qkv_b"])
                blk.attn.proj.weight.copy_(d["proj_w"]); blk.attn.proj.bias.copy_(d["proj_b"])
                m = blk.mlp
                if li % 2 == 0:
                    m.fc1.weight.copy_(d["fc1_w"]); m.fc1.bias.copy_(d["fc1_b"])
                    m.fc2.weight.copy_(d["fc2_w"]); m.fc2.bias.copy_(d["fc2_b"])
                else:
                    m.gate.weight.copy_(d["gate"])
                    for e, ex in enumerate(m.experts):
                        ex.fc1.weight.copy_(d["e1_w"][e]); ex.fc1.bias.copy_(d["e1_b"][e])
                        ex.fc2.weight.copy_(d["e2_w"][e]); ex.fc2.bias.copy_(d["e2_b"][e])
        print(f"M3VIT weights: Edge-MoE release, task {task} gates, patch embed folded for the (x-0.5)/0.5 input", flush=True)
    return model
