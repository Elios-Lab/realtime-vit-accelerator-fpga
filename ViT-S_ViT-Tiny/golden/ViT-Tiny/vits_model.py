# vits_model.py -- FQ-ViT VisionTransformer with the ViT-S shape (12 x 384, 6 heads, MLP 1536, 197 tokens) loaded with
# timm vit_small_patch16_224.augreg_in21k_ft_in1k (FP32 81.39 %).
# Same constructor arguments as FQ-ViT's vit_base_patch16_224 (augreg family: input_quant=False, Normalize 0.5/0.5, LN eps 1e-6).
# env VITS_CKPT = a timm-format state dict (.safetensors or torch .pt/.pth with weights only) to load INSTEAD of the HF weights
# (ViT-S/run_export.sh passes the fine-tuned checkpoint). Returns the model; prints the source and its tensor count.
import os
from functools import partial
import torch
from safetensors.torch import load_file
from models.vit_quant import VisionTransformer
from models.ptq import QIntLayerNorm

HF_ST = os.path.expanduser("~/.cache/huggingface/hub/models--timm--vit_small_patch16_224.augreg_in21k_ft_in1k/snapshots/"
                           "7e2c55630205e1266030f18370f4c6ed1a514b52/model.safetensors")   # sha256 79c03c63...35aa


def load_vits_state(path=None):
    path = path or os.environ.get("VITS_CKPT", "") or HF_ST
    if path.endswith(".safetensors"):
        sd = load_file(path)
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = sd.get("model", sd)
    return path, sd


def vit_small_patch16_224(pretrained=True, quant=False, calibrate=False, cfg=None, **kw):
    model = VisionTransformer(patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, qkv_bias=True,
                              norm_layer=partial(QIntLayerNorm, eps=1e-6), quant=quant, calibrate=calibrate,
                              input_quant=False, cfg=cfg, **kw)
    if pretrained:
        path, sd = load_vits_state()
        missing, unexpected = model.load_state_dict(sd, strict=False)
        own = dict(model.named_parameters())
        miss_p = [k for k in missing if k in own]
        assert not unexpected, f"unexpected keys {unexpected[:5]}"
        assert not miss_p, f"missing parameters {miss_p[:5]}"
        print(f"VIT_S weights: {path} ({len(sd)} tensors; {len(missing)} non-parameter buffers left at init)", flush=True)
    return model
