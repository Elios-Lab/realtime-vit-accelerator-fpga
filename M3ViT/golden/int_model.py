#!/usr/bin/env python3
"""int_model.py -- integer reference model of the M3ViT encoder (129 tokens) in the accelerator arithmetic, built on
the FQ-ViT code.

The script builds the Edge-MoE M3ViT encoder as an FQ-ViT model (m3vit_model.py), calibrates it on 1,000
Cityscapes training images and runs it with every GEMM in the arithmetic of the accelerator, using the
calibrated model's own quantizer parameters. The odd layers are mixture-of-experts layers (moe_int): gate
scores, top-2 selection, weights and the combination are integer operations of the processor, and the experts
run as FFNs of the array on their own tokens. The script then compares the encoder output with the float
encoder of m3vit_float.py on a Cityscapes split (cosine similarity, relative MSE, routing agreement). With
--export it writes instead the constants and the per-stage integer tensors of one image (golden_v2.npz),
which gen_vectors.py turns into simulation vectors. run_export.sh holds the flag set of the deployed design;
the mixture-of-experts layers run only with that set (GFOLD=1, --huang-ln, --sv-exact, strict part h1,
--int-res).

Arithmetic
  GEMM (class IntLinear): mult_c = s_x * s_w_c / s_y per output channel, encoded as M0_c / 2^(15+sh_c) with a
  15-bit M0 (--m0-bits).
    default     acc  = (x_codes - zp_x) @ W_codes^T, wrapped to 24 bits
                code = ((acc * M0_c + 2^(14+sh_c)) >> (15+sh_c)) + round(b_c / s_y) + zp_y
    --bias-acc  the form of the accelerator: the array sums (x_codes - 128) @ W_codes^T in its PMACV_W-bit
                wrapping accumulator field. The requantizer adds (128 - zp_x) * colsum(W) and the bias
                round(b_c / (s_x * s_w_c)) at full width before the multiply. FC2 wraps that sum once more.
  QKt: with the strict part symqk, Q and K are recentred by their zero point and clamped to int8, and the sum
    is wrapped to PMACV_W bits. Otherwise the zero points are removed with the row and column sums.
  SV: with --sv-exact, integer probabilities (0..SMX_PMAX) times clamp(V - zp, -128, 127), wrapped to PMACV_W
    bits and requantized with M0/shift. Otherwise float probabilities times the dequantized V.
  LayerNorm: FQ-ViT's QIntLayerNorm by default. --int-ln, --rtl-ln and --huang-ln select integer forms; the
    last one is the LayerNorm of the accelerator.
  Softmax: FQ-ViT's softmax module by default (log-int-softmax; uniform 8-bit probabilities with --no-lis).
    --int-smx and --shiftmax select integer forms; --shiftmax is the softmax of the accelerator.
  GELU: float GELU between two quantizers (FQ-ViT's placement). With the strict part h1 the FC1 output is an
    8-bit code on a static per-layer scale, so the GELU is a table over 256 input codes.
  Residual: float add and quantizer by default; --int-res is the integer add.
  Patch embedding, final LayerNorm and classifier: FQ-ViT's float forms by default; --int-front and --int-back
    run them as GEMMs of the array.

GFOLD=1 (gamma fold, used with the LayerNorm of the accelerator): every LayerNorm (LN1, LN2, final) outputs
  the normalized value z = (x - mean) / std on its own per-tensor uint8 scale. The scale is calibrated once on
  a batch of 64 training images (GFOLD_PCT = percentile clip, default 100 = min/max) or read from ZFOLD_FILE.
  gamma is multiplied into the weights of the next GEMM (QKV, FC1, classifier), which are re-quantized per
  output channel (symmetric int8), and beta goes into the bias of that GEMM (b' = b + W.beta, exact in float).

NEG128 (the weight code -128 in the packed DI8MAC operand)
  census   (default) the arithmetic above. Counts every weight-side operand equal to -128 and the trigger pairs
           (w1 == -128 and partner w2 < 0, which gives SF = 1 and A1 = -w1 = +128).
  a1_8bit  the 8-bit signed A1 field of the reference design: +128 wraps to -128, and with SF = 1 the pair
           product is negated, so the array computes +128 * x where the model says -128 * x. Every trigger w1
           acts as +128.
  Pairs follow the weight order of the array (host/build_image.py gen_rows):
    static W [in, out]   adjacent output channels (2j, 2j+1); an odd last channel pairs with a zero guard
    runtime K^T (QKt)    W[dim, token]: adjacent tokens; an odd last token pairs with zero
    runtime V (SV)       W[token, dim]: adjacent head dimensions (64 per head, never across a head)
  The feature-side operands (x - 128, Q, probabilities) are not pre-encoded and cannot trigger.

Options
  --city-split S      Cityscapes split that is evaluated (default val)
  --data DIR          not used in this copy (the images come from CITYSCAPES_DIR)
  --limit N           stop after N images (default 0 = all)
  --start N           evaluate only the images [N, ...) of the split
  --bs N              batch size (default 16)
  --board-out FILE    save pix_u8, x_u8 and index of every evaluated image to an npz file (input pixels,
                      final encoder output codes, image index; use with --int-front)
  --export DIR        write golden_v2.npz for one image to DIR, then exit
  --export-img I      image of --export: an index into CITYSCAPES_DIR/val (default 0)
  --no-lis            FQ-ViT configuration without log-int-softmax: uniform 8-bit attention
  --engine-strict     all four strict parts
  --strict-parts L    comma list of strict parts:
                        floor  requantization without the rounding term
                        symqk  signed Q and K, recentred once (no runtime zero-point sums)
                        p127   probabilities of the default softmax rounded to 0..127
                        h1     FC1 output as 8-bit codes on a static per-layer scale (input of the GELU table)
  --float-requant     diagnostic: exact float rescale at the GEMMs and at QKt instead of M0/shift
  --m0-bits N         mantissa bits of M0 (default 15)
  --bias-acc          bias in the accumulator domain and the GEMM form of the accelerator (see above)
  --int-ln            FQ-ViT's integer LayerNorm (its Eq. 22-34) in the encoder layers
  --rtl-ln            integer LayerNorm with PTF shift and Newton reciprocal square root
  --huang-ln          integer LayerNorm of the accelerator: PTF shift, one-pass variance, integer square root
                      and integer reciprocal
  --int-smx           FQ-ViT's integer-exponential softmax with 8-bit probabilities
  --shiftmax          division-free base-2 softmax of the accelerator
  --sv-exact          integer SV path (see above); with h1 also the integer requantization of FC1
  --int-res           integer residual add (PTF codes, two multipliers, one total shift)
  --int-front         integer patch embedding and position residual
  --pe-mode M         patch-embedding accumulator: wrap (PMACV_W-bit wrap, default), ideal (no limit), wrapsum
                      (wrap, add the bias, wrap again)
  --int-back          integer final LayerNorm on the CLS token, classifier as a GEMM, argmax on the output codes
  --ref-sat           arithmetic of the reference design: 16-bit saturation after every product and the -128
                      operand gap

Environment
  FQVIT_DIR           FQ-ViT code (models/, config.py, test_quant.py); default: fq_vit next to this script
  MODEL               m3vit (the only model of this copy)
  CITYSCAPES_DIR      Cityscapes in the 128x256 multi-task version (train/image/<i>.npy, val/image/<i>.npy)
  M3VIT_W             folder with the Edge-MoE float32 weights (read by m3vit_float.py)
  HW_SHMIN            lowest requantizer shift of the array GEMMs (default 5, the range of wl_requant)
  PMACV_W             width of the accumulator field of the array in bits (default 22; the RTL and the run
                      scripts use 24)
  GFOLD, GFOLD_PCT    LayerNorm gamma fold (see above)
  ZFOLD_FILE          JSON file with the LayerNorm output scales of the gamma fold (replaces their calibration)
  CALIB_SAVE=file     save the calibrated quantizer tensors and the GELU input scales, then exit
  CALIB_LOAD=file     load them in place of the fresh calibration
  ZP128CAP=1          the QKV GEMM returns unclamped codes; Q, K and V are recentred and clamped to int8 where
                      they are used, as the hardware stores them at zero point 128
  SMX_PMAX            full scale of the probability codes (default 255; the run scripts use 128)
  SMX28               ceil (default) | vc: form of the base-2 exponential of --shiftmax
  LN10                precision of std and 1/std in the LayerNorm of the accelerator: both (default) = both
                      truncated to LN10_BITS (10) significant bits, std / inv = one of them, wide = full width,
                      stats = full width plus a count of the output codes that each truncation would change
  LNRND               1 (default) = round to nearest at the LayerNorm output, 0 = truncate
  ERRSTAT=1           print error statistics of the integer LayerNorm and softmax against float
  NEG128              census (default) | a1_8bit (see above)
  CLIP127=1           static weight codes -128 become -127
  CENTER=1, ZGAP=0, ZSAT_SCOPE=enc   variants of --ref-sat: centred sums, no -128 gap, encoder only
  ZSAT_FAST           1 (default) = fused GPU kernel for --ref-sat (module zsat_triton, not part of this
                      repository); 0 = plain loop
  RUN_TAG             tag in the name of the result file

Output: progress lines, the cosine similarity and the relative MSE against the float encoder, the routing
agreement per mixture-of-experts layer, and checks_<RUN_TAG>_<n>.json next to this script.
In the printed text, [28] stands for the publication of the integer LayerNorm and softmax that these units follow.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torchvision.datasets as tvd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("FQVIT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fq_vit")))  # FQ-ViT code (models/, config.py, test_quant.py)
from config import Config                      # noqa: E402
from models import vit_base_patch16_224, deit_small_patch16_224   # noqa: E402
from m3vit_model import m3vit_encoder   # noqa: E402  Edge-MoE M3ViT encoder
import m3vit_float as M3F   # noqa: E402
MODEL = os.environ.get("MODEL", "m3vit")
assert MODEL == "m3vit", MODEL   # this copy runs only the M3ViT encoder
DEIT = MODEL == "deit_small"
NORM_MEAN = (0.485, 0.456, 0.406) if DEIT else (0.5, 0.5, 0.5)
NORM_STD = (0.229, 0.224, 0.225) if DEIT else (0.5, 0.5, 0.5)
CROP_PCT = 0.875 if DEIT else 0.9
def to_u8(im):
    """normalized image tensor [B,3,H,W] -> exact uint8 pixels (Normalize 0.5/0.5: (im*0.5+0.5)*255)."""
    if not DEIT:
        return torch.round((im.double() * 0.5 + 0.5) * 255).long()
    m = torch.tensor(NORM_MEAN, dtype=torch.float64, device=im.device).view(1, 3, 1, 1)
    sd = torch.tensor(NORM_STD, dtype=torch.float64, device=im.device).view(1, 3, 1, 1)
    return torch.round((im.double() * sd + m) * 255).long()
from test_quant import build_transform, seed   # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SUBSET = os.environ.get("IMAGENET_SUBSET", "imagenet_fqvit_subset")  # calibration images (train/, val/)
FULL = os.environ.get("IMAGENET_DIR", "imagenet_fqvit_full")  # ImageNet-1k validation (val/)
CITY = os.environ.get("CITYSCAPES_DIR", "cityscapes_mtan_128")  # Cityscapes, 128x256 multi-task version


class CityNpy(torch.utils.data.Dataset):
    """MTAN CityScapes 128x256: image/<i>.npy (128,256,3) float64 in [0,1] (= k/255) -> ((x-0.5)/0.5 CHW, i)."""
    def __init__(self, root):
        self.d = os.path.join(root, "image")
        self.n = len([f for f in os.listdir(self.d) if f.endswith(".npy")])
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        a = np.load(os.path.join(self.d, f"{i}.npy"))
        u = np.round(a * 255.0)
        assert np.abs(a * 255.0 - u).max() < 1e-6, "MTAN pixel not on the k/255 grid"
        x = torch.from_numpy(u / 255.0).permute(2, 0, 1).float()
        return (x - 0.5) / 0.5, i


def CITY_TRAIN():
    return CityNpy(os.path.join(CITY, "train"))


def m0_shift(mult, mb=15, hw=True):
    """RTL requant encoding: mult = M0 / 2^(mb+shift), M0 in [2^(mb-1),2^mb-1].
    mb = mantissa bits (15 = deployed; 18 still fits the DSP48E2 27x18 port).
    hw=True keeps the shift at or above HW_SHMIN (5 = the lowest shift of wl_requant) by scaling M0 down."""
    if mult <= 0:
        return 0, 5
    e = math.ceil(math.log2(mult)); frac = mult / 2.0**e
    while frac < 0.5: e -= 1; frac = mult / 2.0**e
    while frac >= 1.0: e += 1; frac = mult / 2.0**e
    m = round(frac * (1 << mb))
    if m >= (1 << mb): m = (1 << (mb - 1)); e += 1
    if hw and -e < HW_SHMIN:
        m = int(round(m * 2.0 ** (-e - HW_SHMIN))); e = -HW_SHMIN
    return int(m), int(-e)


HW_SHMIN = int(os.environ.get("HW_SHMIN", "5"))


def mm_int(a_i64, w_f32):
    """exact integer matmul in fp32, K in chunks of 128 (|chunk sum| <= 128*255*128 < 2^24, exact in fp32).
    a int64 [..,M,K], w fp32 [K,N] int-valued."""
    a = a_i64.float()
    K = a.shape[-1]
    out = None
    for k0 in range(0, K, 128):
        p = (a[..., k0:k0 + 128] @ w_f32[..., k0:k0 + 128, :]).long()
        out = p if out is None else out + p
    return out


def wrap24(a):
    """Exact 24-bit two's-complement wrap (accumulator of the default GEMM path of IntLinear).
    FC2 sums can exceed 2^23, so the model wraps as the hardware does."""
    L = 1 << 23
    return ((a + L) % (1 << 24)) - L


def wrap22(a):
    """Exact 22-bit two's-complement wrap (a 22-bit PMACV field; wrapP is the form used below).
    The array always recentres the feature map by 128; the host folds (128-zp_in)*colsum(W) into the
    requantizer bias; FC2's rq_wrap mode wraps (acc+bias) once more, which recovers the true value
    exactly while |acc_true+bias| < 2^21."""
    L = 1 << 21
    return ((a + L) % (1 << 22)) - L


#  env PMACV_W: width of the PMACV accumulator field of the array in bits (default 22; the RTL and the run
#  scripts use 24). Used for every array-side wrap below (wrapP).
PMACV_W = int(os.environ.get("PMACV_W", "22"))

#  additional checks (environment switches; the defaults leave the arithmetic unchanged)
CLIP127 = os.environ.get("CLIP127", "0") == "1"   # static weight codes -128 -> -127
CENTER = os.environ.get("CENTER", "0") == "1"     # --ref-sat on centered sums (x - zp_x)
ZGAPON = os.environ.get("ZGAP", "1") == "1"       # --ref-sat with the -128 encoding gap
ZSAT_ENC_ONLY = os.environ.get("ZSAT_SCOPE", "all") == "enc"   # --ref-sat in the encoder only
def clipw(W):
    return torch.clamp(W, min=-127) if CLIP127 else W


def wrapP(a):
    """Exact PMACV_W-bit two's-complement wrap (wrapP == wrap22 at the default)."""
    L = 1 << (PMACV_W - 1)
    return ((a + L) % (1 << PMACV_W)) - L


class IntLinear:
    """Engine-shaped integer Linear: codes-in -> codes-out."""

    def __init__(self, qlin, qact_in, qact_out, wrap_md=False):
        qi, qo = qact_in.quantizer, qact_out.quantizer
        wq = qlin.quantizer
        self.wrap_md = wrap_md             # FC2: rq_wrap of the requantizer (ab wrapped to PMACV_W bits)
        with torch.no_grad():
            W = clipw(wq.quant(qlin.weight).to(DEV))       # [out,in] codes (CLIP127)
            self.Wt = W.t().contiguous().float()           # [in,out]
            self.Wt = a1_apply(self.Wt, 1, getattr(IntLinear, "TAG", None))  # -128 census / a1_8bit (pairs = adjacent output channels)
            self.fold = (W.double().sum(dim=1)).long()     # colsum, * (128-zp) below
            s_w = wq.scale.to(DEV).double().reshape(-1)    # per-channel [out]
            self.s_x = float(qi.scale)
            self.zp_x = int(qi.zero_point)
            self.fold = (128 - self.zp_x) * self.fold      # (128-zp_in)*colsum
            self.s_y = float(qo.scale)
            self.zp_y = int(qo.zero_point)
            self.lo, self.hi = qo.bit_type.lower_bound, qo.bit_type.upper_bound
            mult = (self.s_x * s_w / self.s_y).cpu().numpy()
            M0 = np.zeros(len(mult), np.int64); SH = np.zeros(len(mult), np.int64)
            for i, mu in enumerate(mult):
                M0[i], SH[i] = m0_shift(float(mu), IntLinear.MB)
            self.M0 = torch.from_numpy(M0).to(DEV)
            self.SH = torch.from_numpy(SH).to(DEV)
            self.mult_exact = (self.s_x * s_w / self.s_y)   # per-channel float
            b = qlin.bias.detach().to(DEV).double() if qlin.bias is not None \
                else torch.zeros(W.shape[0], device=DEV, dtype=torch.float64)
            self.bias = torch.round(b / self.s_y).long() + self.zp_y
            self.b_float = b / self.s_y                      # unrounded bias/s_y
            # accumulator-domain bias (TFLite/gemmlowp style): quantized at the
            # FINE accumulator scale s_x*s_w, added BEFORE the requant multiply
            # so its precision survives -- vs the coarse output-scale round above
            self.bias_acc = torch.round(b / (self.s_x * s_w)).long()

    STRICT = False                     # floor requant, no rounding (strict part "floor")
    FLOAT_REQ = False                  # diagnostic: exact float rescale (no M0/shift)
    MB = 15                            # M0 mantissa bits (15 deployed; 18 fits DSP)
    BIAS_ACC = False                   # add bias in accumulator domain (fine)
    def __call__(self, x_codes):
        acc = wrap24(mm_int(x_codes - self.zp_x, self.Wt))
        if IntLinear.FLOAT_REQ:
            code = (torch.round(acc.double() * self.mult_exact
                                + self.b_float).long() + self.zp_y)
            return torch.clamp(code, self.lo, self.hi)
        mb = IntLinear.MB
        rnd = 0 if IntLinear.STRICT else (1 << (mb - 1 + self.SH).long()).long()
        if IntLinear.BIAS_ACC:
            # form of the accelerator: the PMACV field accumulates (x-128) @ W modulo 2^PMACV_W; the
            # requantizer adds fold+bias wide (30 bits), FC2 additionally wraps the sum.
            zs = ZSAT and not getattr(self, "nozsat", False)
            if zs:
                eng = zsat_mm(x_codes - (self.zp_x if CENTER else 128), self.Wt.long())
            else:
                eng = wrapP(mm_int(x_codes - 128, self.Wt))
            ab = eng + (0 if (zs and CENTER) else self.fold) + self.bias_acc
            if self.wrap_md:
                ab = wrap16(ab) if zs else wrapP(ab)
            code = ((ab * self.M0) + rnd >> (mb + self.SH)) + self.zp_y
        else:
            code = ((acc * self.M0 + rnd) >> (mb + self.SH)) + self.bias
        #  ZP128CAP: the RTL captures Q/K/V at offset-binary zp 128 (wl_system eng_zp_out), i.e. the stored
        #  operand is clamp(y,-128,127); the u8 clamp around zp_a below would clip it to [-zp_a, 255-zp_a] first.
        #  Callers recentre and clamp to int8, so the Q/K/V instance returns the unclamped code.
        if getattr(self, "noclamp", False):
            return code
        return torch.clamp(code, self.lo, self.hi)

    def dequant(self, codes):
        return (codes - self.zp_y).double() * self.s_y


def isqrt_recip_q16_t(v):
    """Newton reciprocal square root in torch (Q16), used by rtl_ln_codes."""
    out = torch.full_like(v, 0x7FFFFFFF)
    pos = v > 0
    vv = torch.clamp(v[pos], min=65)
    msb = torch.floor(torch.log2(vv.double())).long()
    msb = torch.where((1 << (msb + 1)) <= vv, msb + 1, msb)
    msb = torch.where((1 << msb) > vv, msb - 1, msb)
    e = msb - 16
    k = torch.where(e >= 0, e >> 1, -((-e + 1) >> 1))
    vm = torch.where(k >= 0, vv >> (2 * k), vv << (-2 * k))
    y = torch.full_like(vm, 46341)
    for _ in range(6):
        y2 = (y * y) >> 16
        vy2 = (vm * y2) >> 16
        term = (3 << 15) - (vy2 >> 1)
        y = torch.clamp((y * term) >> 16, min=1)
    yf = torch.where(k >= 0, y >> k, y << (-k))
    out[pos] = torch.clamp(yf, min=1)
    return out


def rtl_ln_codes(x_f, in_q, out_q, gamma_f, beta_f):
    """Integer LN (option --rtl-ln): PTF per-channel shift + Newton reciprocal square root.
    Produces uint8 codes with the zero point of out_q. Constants derived from the model's quantizers."""
    Dloc = x_f.shape[-1]
    in_scale = in_q.scale.detach().to(DEV).double().reshape(-1)
    base = in_scale.min()
    alpha = torch.round(torch.log2(in_scale / base)).long()        # 0..3 PTF
    code = torch.round(x_f.double() / in_scale)                    # PTF quant
    xq = (code.long() << alpha) << 5                               # PTF then Q12
    s = xq.sum(-1, keepdim=True)
    mean = torch.where(s >= 0, s // Dloc, -((-s) // Dloc))
    dd = xq - mean
    var = torch.clamp((dd * dd).sum(-1, keepdim=True) // Dloc, min=17)
    inv = isqrt_recip_q16_t(var >> 8)
    gamma_q = torch.round(gamma_f.detach().to(DEV).double() * 4096).long()
    beta_q = torch.round(beta_f.detach().to(DEV).double() * 4096).long()
    s_out = float(out_q.scale); zp = int(out_q.zero_point)
    m0, sh = m0_shift(1.0 / (4096.0 * s_out))
    # normalize precision: >>12 after the 1/std multiply, >>16 after the gamma multiply
    xn = (dd * inv) >> 12
    sc = (xn * gamma_q) >> 16
    wb = sc + beta_q
    v = ((wb * m0) >> (15 + sh)) + zp
    return torch.clamp(v, 0, out_q.bit_type.upper_bound).long()


def isqrt_floor_t(v):
    """elementwise floor(sqrt(v)) in integers: the integer square root of the LayerNorm of the accelerator
    (rtl_ln_codes uses a Newton reciprocal square root instead). v >= 1."""
    r = torch.floor(torch.sqrt(v.double())).long()
    r = torch.where((r + 1) * (r + 1) <= v, r + 1, r)   # correct float error
    r = torch.where(r * r > v, r - 1, r)
    return torch.clamp(r, min=1)


#  env LN10: precision of std and 1/std in the integer LayerNorm of the accelerator. The method that this
#  LayerNorm follows keeps std and 1/std at 10 bits. The operands here carry the PTF shift and <<5, so that
#  becomes 10 significant bits (same relative precision; env LN10_BITS changes the count).
#    both    std and 1/std truncated (default; RTL wl_ln_tail LN_SIG = 10)
#    wide    std and 1/std at full width
#    stats   full-width result returned; also counts how many output codes the three truncated forms
#            would change (printed at exit)
#    std     std truncated to 10 significant bits, 1/std from it
#    inv     1/std truncated to 10 significant bits
LN10 = os.environ.get("LN10", "both")
#  env LNRND=1 adds the half LSB before the final >>(15+sh) of the LayerNorm output (round to nearest).
#  LNRND=0 truncates.
LNRND = os.environ.get("LNRND", "1") == "1"      # default on (RTL default; the RTL define LN_TRUNC = 0)
LN10_BITS = int(os.environ.get("LN10_BITS", "10"))
LN10_ACC = {k: [0, 0, 0] for k in ("std", "inv", "both")}   # [n, diff, max|d|]
LN10_N = [0]


def sig_trunc(v, bits):
    """floor v (int64, >= 1) to its top `bits` significant bits"""
    bl = torch.floor(torch.log2(v.double())).long() + 1
    bl = torch.where((v >> bl) > 0, bl + 1, bl)              # log2 rounding guards
    bl = torch.where((v >> (bl - 1).clamp(min=0)) == 0, bl - 1, bl)
    e = torch.clamp(bl - bits, min=0)
    return (v >> e) << e


def _ln10_report():
    if LN10 == "stats" and LN10_N[0]:
        print(f"LN10 ({LN10_BITS} significant bits) over {LN10_N[0]} LN calls:")
        for k, (n, d, m) in LN10_ACC.items():
            print(f"  {k:5s}: {d}/{n} output codes differ ({100.0*d/max(n,1):.4f} %), max |diff| {m}")


import atexit                                                  # noqa: E402
atexit.register(_ln10_report)

#  env ERRSTAT=1: error of the integer LN and softmax against exact float on the same quantized inputs, in
#  output codes (softmax on the 255 and on the 128 probability scale). Printed at exit.
ERRSTAT = os.environ.get("ERRSTAT", "") == "1"
ERR = {"ln": torch.zeros(12, dtype=torch.long), "sm255": torch.zeros(12, dtype=torch.long),
       "sm128": torch.zeros(12, dtype=torch.long)}
ERRSUM = {"ln": [0, 0], "sm255": [0, 0], "sm128": [0, 0]}      # [sum|e|, n]


def _err_acc(key, e):
    e = e.abs().reshape(-1).long()
    ERR[key] += torch.bincount(e.clamp(max=11).cpu(), minlength=12)
    ERRSUM[key][0] += int(e.sum()); ERRSUM[key][1] += e.numel()


def _err_report():
    if not ERRSTAT or ERRSUM["ln"][1] == 0:
        return
    for key, scale, name in (("ln", 255, "LayerNorm (u8 codes)"),
                             ("sm255", 255, "softmax, our 255 scale"),
                             ("sm128", 128, "softmax at [28]'s 128 scale")):
        h = ERR[key].double(); n = h.sum()
        avg = ERRSUM[key][0] / max(ERRSUM[key][1], 1)
        print(f"ERRSTAT {name}: n={int(n)}  zero {100*h[0]/n:.2f} %  |e|=1 {100*h[1]/n:.2f} %"
              f"  2..9 {100*h[2:10].sum()/n:.3f} %  >=10 {100*h[10:].sum()/n:.4f} %"
              f"  avg |e| {avg:.3f} codes = {100*avg/scale:.3f} % of full scale")


atexit.register(_err_report)


def huang_ln_codes(x_f, in_q, out_q, gamma_f, beta_f, fold_key=None):
    """Integer LN of the accelerator: one-pass variance E(x^2)-E(x)^2, then an integer square root and an
    integer reciprocal for 1/std. Same PTF front end and same Q8 normalize scale as rtl_ln_codes; only the
    1/std primitive differs. With fold_key (GFOLD) the result is the normalized value on its own scale
    (_ln_fold_out), returned with the quantizer of that scale."""
    Dloc = x_f.shape[-1]
    in_scale = in_q.scale.detach().to(DEV).double().reshape(-1)
    base = in_scale.min()
    alpha = torch.round(torch.log2(in_scale / base)).long()
    # clamp to 9-bit signed: the LN `tok` port is 9 bits wide so that the PTF outlier channels (alpha=0,
    # smallest scale) keep their range; an int8 clamp [-128,127] would cut them. xq inside the LN
    # is 18 bits wide.
    code = torch.clamp(torch.round(x_f.double() / in_scale), -256, 255)
    xq = (code.long() << alpha) << 5
    s = xq.sum(-1, keepdim=True)
    mean = torch.where(s >= 0, s // Dloc, -((-s) // Dloc))       # E(x)
    msq = (xq * xq).sum(-1, keepdim=True) // Dloc                # E(x^2)
    var = torch.clamp(msq - mean * mean, min=17)                 # one-pass variance
    std = isqrt_floor_t(var)                                     # integer Sqrt
    # 1/std on the same scale as isqrt_recip_q16_t(var>>8) of rtl_ln_codes (~2^28/sqrt(var)), so xn lands
    # in the same Q16 and the gamma/requant constants downstream are shared.
    inv = (1 << 28) // std                                       # integer recip
    if LN10 in ("std", "both"):
        std10 = sig_trunc(std, LN10_BITS)
    if LN10 == "std":
        inv = (1 << 28) // std10
    elif LN10 == "inv":
        inv = sig_trunc(inv, LN10_BITS)
    elif LN10 == "both":
        inv = sig_trunc((1 << 28) // std10, LN10_BITS)
    dd = xq - mean
    if fold_key is not None:                                 # gamma fold (GFOLD)
        return _ln_fold_out(dd, inv, fold_key)
    gamma_q = torch.round(gamma_f.detach().to(DEV).double() * 4096).long()
    beta_q = torch.round(beta_f.detach().to(DEV).double() * 4096).long()
    s_out = float(out_q.scale); zp = int(out_q.zero_point)
    m0, sh = m0_shift(1.0 / (4096.0 * s_out))
    def _out(inv_):
        xn = (dd * inv_) >> 12                                   # dd*256/std, Q8
        sc = (xn * gamma_q) >> 16
        wb = sc + beta_q
        rnd = (1 << (14 + sh)) if LNRND else 0               # round to nearest (LNRND=1)
        v = ((wb * m0 + rnd) >> (15 + sh)) + zp
        return torch.clamp(v, 0, out_q.bit_type.upper_bound).long()
    out = _out(inv)
    if ERRSTAT:
        xdq = code * in_scale                                    # same quantized input
        mu = xdq.mean(-1, keepdim=True)
        var_f = ((xdq - mu) ** 2).mean(-1, keepdim=True)
        yf = (xdq - mu) / torch.sqrt(var_f + 1e-6) * gamma_f.detach().to(DEV).double() \
            + beta_f.detach().to(DEV).double()
        ref = torch.clamp(torch.round(yf / s_out) + zp, 0, out_q.bit_type.upper_bound).long()
        _err_acc("ln", out - ref)
    if LN10 == "stats":
        s10 = sig_trunc(std, LN10_BITS)
        alts = {"std": (1 << 28) // s10,
                "inv": sig_trunc(inv, LN10_BITS),
                "both": sig_trunc((1 << 28) // s10, LN10_BITS)}
        LN10_N[0] += 1
        for k, a in alts.items():
            d = (_out(a) - out).abs()
            acc = LN10_ACC[k]
            acc[0] += d.numel(); acc[1] += int((d > 0).sum()); acc[2] = max(acc[2], int(d.max()))
    return out


SMX_FR = 16          # Q16 base-2 exponent
#  env SMX28: form of the base-2 exponential 2^(u+v) in the softmax. The published form takes
#  u = CEIL(log2e*x), so v is in (-1,0] and 2^v ~ 1+0.5v is the chord over [-1,0]. With u = floor
#  (v in [0,1)) the same chord is 2^u*(1+v).
#    ceil  the published form, written as floor u with (1+v)  (default; RTL wl_softmax_lane default)
#    vc    floor u with 1+0.5v, which underestimates 2^v by up to 25 %  (RTL define SMX_VC_FLOOR)
SMX28 = os.environ.get("SMX28", "ceil")
SMX_VSH = 1 if SMX28 == "vc" else 0      # v shift: (1+v) vs (1+0.5v)
#  env SMX_PMAX: softmax output scale (probabilities 0..PMAX): 255 = 8 bit (default); 128 = the scale of the
#  run scripts. The SV GEMM consumes the probability codes on the same scale (pv in 0..PMAX).
SMX_PMAX = int(os.environ.get("SMX_PMAX", "255"))
SMX_ZSH = 16         # host-constant fractional bits for cz


def shiftmax_probs(code, sf, pmax=255):
    """Division-free softmax of the accelerator (option --shiftmax): base-2 exponential
    2^(u+v) ~= 2^u*(1+v) (SMX28=ceil) or 2^u*(1+0.5v) (SMX28=vc) and log2 ~= (w + k - 1) for a sum
    S = k*2^w, so normalizing is just subtracting (w+k-1) in the base-2 exponent domain -- no divide.
    Fully integer: operates on the attention codes with one host-precomputed constant cz = round(sf *
    log2(e) * 2^(FR+ZSH)); z = (dcode*cz)>>ZSH is log2(e)*(score-max) in Q16.
    Returns the probabilities as floats in [0,1] on the pmax grid (= round(p*pmax/2^FR)/pmax)."""
    FR, ZSH = SMX_FR, SMX_ZSH
    LOG2E = 1.4426950408889634
    cz = int(round(sf * LOG2E * (1 << (FR + ZSH))))       # host per-layer const
    maxc = code.max(-1, keepdim=True).values
    dcode = (code - maxc).long()                          # <= 0
    z = (dcode * cz) >> ZSH                                # log2(e)*d (Q16, <=0)
    u = z >> FR                                           # floor (arith), <= 0
    vfix = z - (u << FR)                                  # [0, 2^FR)
    expd = (((1 << FR) + (vfix >> SMX_VSH)) >> (-u))      # (1+v)>>(-u) or (1+0.5v)>>(-u), Q16 (SMX28)
    S = expd.sum(-1, keepdim=True)                        # Q16, >= 2^FR
    sbits = torch.floor(torch.log2(S.double())).long()
    w = sbits - FR                                        # floor(log2(S_real)) >= 0
    k_q16 = S >> w                                        # k in Q16, [2^FR, 2^FR+1)
    L = (w << FR) + (k_q16 - (1 << FR))                   # (w + k - 1) in Q16
    z2 = z - L                                            # base-2 exponent, <= 0
    u2 = z2 >> FR
    v2 = z2 - (u2 << FR)
    p = (((1 << FR) + (v2 >> SMX_VSH)) >> (-u2))          # prob in Q16 (same form)
    pq = ((p * pmax + (1 << (FR - 1))) >> FR).clamp(0, pmax)
    return pq.double() / pmax


def ptf_residual_codes(x_f, old_q, y_codes, s_y, zp_y, new_q,
                       cap=None, key=None):
    """Integer residual add (option --int-res): old PTF codes +
    GEMM-out codes -> next PTF codes, all integer. The host aligns both scale
    ratios to ONE total shift TS (both M0 < 2^17):
      acc  = (old9<<alpha_old)*M0a + y9*M0b
      code = clamp(((acc + 1<<(TS+an-1)) >> (TS+an)) + zp_new, 0, 255)
    Returns the dequantized next x_f (float, on the new grid)."""
    so = old_q.scale.detach().to(DEV).double().reshape(-1)
    bo = so.min(); ao = torch.round(torch.log2(so / bo)).long()
    sn = new_q.scale.detach().to(DEV).double().reshape(-1)
    bn = sn.min(); an = torch.round(torch.log2(sn / bn)).long()
    zpn = int(new_q.zero_point)
    r1 = float(bo / bn); r2 = float(s_y / bn)
    TS = 16 - int(math.ceil(math.log2(max(r1, r2))))
    M0a = int(round(r1 * (1 << TS))); M0b = int(round(r2 * (1 << TS)))
    old9 = torch.clamp(torch.round(x_f.double() / so), -256, 255).long()
    y9 = (y_codes - zp_y).long()
    acc = (old9 << ao) * M0a + y9 * M0b
    sh = (TS + an)                                   # per-channel total shift
    code = ((acc + (torch.ones_like(acc) << (sh - 1))) >> sh) + zpn
    code = torch.clamp(code, 0, 255)
    if cap is not None and key is not None:          # RTL TB vectors
        cap[key] = dict(old_u8=(old9 + int(old_q.zero_point)).clamp(0, 255),
                        y_u8=y_codes, new_u8=code, ao=ao, an=an,
                        M0a=M0a, M0b=M0b, TS=TS,
                        zpo=int(old_q.zero_point), zpy=zp_y, zpn=zpn)
    return ((code - zpn).double() * sn).float()


def quant_codes(qact, x_float):
    q = qact.quantizer
    code = torch.round(x_float / float(q.scale)) + int(q.zero_point)
    return torch.clamp(code, q.bit_type.lower_bound,
                       q.bit_type.upper_bound).long()


def dequant(qact, codes):
    q = qact.quantizer
    return (codes - int(q.zero_point)).double() * float(q.scale)


# ===== integer patch embedding + classifier (both run on the array, as in the reference design).
# FQ-ViT's model has input_quant=False (float conv input) and a float head/argmax; these are the INT8
# forms of the array. Pixels after resize/crop are uint8 and Normalize(0.5,0.5) is x = (u-127.5)/127.5
# EXACTLY, so the conv = s_w/127.5 * (sum W(u-128) + 0.5*sum W) + b: the array sees u-128 (the
# global MSB-flip FM recenter), 0.5*sum W folds into the requant bias.
ACC_MAX = {"pe": 0, "head": 0, "pe_ab": 0}  # census: largest |partial sum|, |acc+bias|
# ===== arithmetic of the reference design (--ref-sat) =====
# The array's sum saturates to the 16-bit PMACV after EVERY product (each PE adds one product per lane
# and saturates; reference design, Sec. V), in the order of the array (k ascending within a pass, passes
# in order); the 25-bit operand's 8-bit A1 field cannot hold +128, so a pair (w1 = -128, w2 < 0) encodes
# A1 = -w1 = +128 -> aliases to -128 -> that product's sign flips (the -128 gap). Folds/biases are added
# WIDE in the requant, FC2's mod-wrap is at PMACV_W = 16. = the RTL built with the define REF_EXACT.
ZSAT = False
NEG128 = os.environ.get("NEG128", "census")
GFOLD = os.environ.get("GFOLD", "0") == "1"
GFOLD_PCT = float(os.environ.get("GFOLD_PCT", "100"))
ZFOLD = {}


class _BT:
    lower_bound, upper_bound = 0, 255


class ZQ:
    """quantizer-like object for a folded LN output (uint8, per-tensor)."""
    def __init__(self, lo, hi):
        lo, hi = min(lo, 0.0), max(hi, 0.0)
        sc = max(hi - lo, 1e-6) / 255.0
        self.scale = torch.tensor(sc)
        self.zero_point = torch.tensor(float(min(max(round(-lo / sc), 0), 255)))
        self.bit_type = _BT()
        self.lo, self.hi = lo, hi


#  env ZFOLD_FILE: load the deployed LN output scales from a JSON file (zfold_*.json, where a run script sets
#  it) instead of calibrating them here: the lazy calibration subsamples with torch.randint on the GPU, whose
#  stream differs between GPU models, so a run on another machine would otherwise evaluate different scales.
if os.environ.get("ZFOLD_FILE", ""):
    for _k, _s, _z in json.load(open(os.environ["ZFOLD_FILE"])):
        _q = ZQ(0.0, 1.0)
        _q.scale, _q.zero_point = torch.tensor(_s), torch.tensor(float(_z))
        ZFOLD[tuple(_k)] = _q
    print(f"ZFOLD_FILE: {len(ZFOLD)} deployed LN scales from {os.environ['ZFOLD_FILE']}", flush=True)


class ZQAct:
    def __init__(self, q):
        self.quantizer = q


def _ln_fold_out(dd, inv, key):
    xn = (dd * inv) >> 12                                    # z * 2^16 (same Q as the gamma path)
    zq = ZFOLD.get(key)
    if zq is None:                                           # lazy calibration (first = calibration batch)
        z = (xn.double() / 65536.0).flatten()
        if z.numel() > 8_000_000:
            z = z[torch.randint(0, z.numel(), (8_000_000,), device=z.device)]
        if GFOLD_PCT >= 100:
            lo, hi = float(z.min()), float(z.max())
        else:
            lo = float(torch.quantile(z.float(), (100.0 - GFOLD_PCT) / 100.0))
            hi = float(torch.quantile(z.float(), GFOLD_PCT / 100.0))
        zq = ZFOLD[key] = ZQ(lo, hi)
        print(f"GFOLD calib {key}: z in [{lo:.3f}, {hi:.3f}] -> scale {float(zq.scale):.5f} zp {int(zq.zero_point)}", flush=True)
    m0, sh = m0_shift(1.0 / (65536.0 * float(zq.scale)))
    rnd = (1 << (14 + sh)) if LNRND else 0
    v = ((xn * m0 + rnd) >> (15 + sh)) + int(zq.zero_point)
    return torch.clamp(v, 0, 255).long(), zq


def _fold_weights(lin, gamma, beta):
    """W'[n,c] = W[n,c]*gamma_c re-quantized per output channel (symmetric int8); b' = b + W.beta."""
    W = lin.weight.detach().to(DEV).double()
    g = gamma.detach().to(DEV).double(); bt = beta.detach().to(DEV).double()
    Wf = W * g[None, :]
    b = lin.bias.detach().to(DEV).double() if lin.bias is not None else torch.zeros(W.shape[0], device=DEV, dtype=torch.float64)
    bf = b + W @ bt
    s_w = Wf.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    Wq = torch.clamp(torch.round(Wf / s_w[:, None]), -127, 127)
    return Wq, s_w, bf


def fold_intlinear(il, lin, gamma, beta, zq):
    """rebuild an IntLinear for input = folded LN codes (zq) and folded weights/bias."""
    Wq, s_w, bf = _fold_weights(lin, gamma, beta)
    il.Wt = Wq.t().contiguous().float()
    il.s_x = float(zq.scale); il.zp_x = int(zq.zero_point)
    il.fold = (128 - il.zp_x) * Wq.sum(dim=1).long()
    mult = (il.s_x * s_w / il.s_y).cpu().numpy()
    M0 = np.zeros(len(mult), np.int64); SH = np.zeros(len(mult), np.int64)
    for i, mu in enumerate(mult):
        M0[i], SH[i] = m0_shift(float(mu), IntLinear.MB)
    il.M0 = torch.from_numpy(M0).to(DEV); il.SH = torch.from_numpy(SH).to(DEV)
    il.mult_exact = il.s_x * s_w / il.s_y
    il.bias = torch.round(bf / il.s_y).long() + il.zp_y
    il.b_float = bf / il.s_y
    il.bias_acc = torch.round(bf / (il.s_x * s_w)).long()
    il._folded = True
    return il

assert NEG128 in ("census", "a1_8bit"), NEG128
N128 = {"static": {}, "K": torch.zeros(12, 3, dtype=torch.long), "V": torch.zeros(12, 3, dtype=torch.long),
        "Kel": 0, "Vel": 0}


def pair_split(W, dim):
    """even/odd views along `dim` (odd tail dropped: its partner is a zero guard -> never SF=1)."""
    n = (W.shape[dim] // 2) * 2
    return W.narrow(dim, 0, n).unfold(dim, 2, 2)      # [..., n/2, ..., 2] (last axis = pair)


def neg128_pairs(W, dim):
    """-> (n128, trig, a2_128) and the trigger mask over w1 positions (same shape as W)."""
    n = (W.shape[dim] // 2) * 2
    w1 = W.narrow(dim, 0, n).index_select(dim, torch.arange(0, n, 2, device=W.device))
    w2 = W.narrow(dim, 0, n).index_select(dim, torch.arange(1, n, 2, device=W.device))
    trig = (w1 == -128) & (w2 < 0)
    mask = torch.zeros_like(W, dtype=torch.bool)
    mask.index_copy_(dim, torch.arange(0, n, 2, device=W.device), trig)
    return int((W == -128).sum()), int(trig.sum()), int((w2 == -128).sum()), mask


def a1_apply(W, dim, tag=None):
    """census the weight-side operand W (pairs along `dim`); in a1_8bit mode return W with every
    trigger w1 replaced by +128 (8-bit A1 field)."""
    n128, trig, a2, mask = neg128_pairs(W, dim)
    if tag is not None:
        N128["static"][tag] = {"n128": n128, "trig": trig, "a2_128": a2, "elements": int(W.numel())}
    if NEG128 == "a1_8bit" and trig:
        W = torch.where(mask, torch.full_like(W, 128), W)
    return W


def wrap16(a):
    L = 1 << 15
    return ((a + L) % (1 << 16)) - L


def zgap(W):
    """[.., K, N] engine weights -> effective weights under the -128 gap."""
    W = W.clone()
    #  pairs (2j, 2j+1); an odd last column pairs with padding (0): no gap
    npair = W.shape[-1] // 2
    e = W[..., 0:2 * npair:2]; o = W[..., 1:2 * npair:2]
    e[(e == -128) & (o < 0)] = 128
    return W


#  env ZSAT_FAST (default 1, used on CUDA only): fused Triton kernel zsat_triton.zsat_mm_fast, the SAME
#  per-element ops in the SAME order as the loop below (k ascending, clamp after each product) with the
#  running sum in registers. The module zsat_triton is not part of this repository: set ZSAT_FAST=0 to run
#  the loop below.
ZSAT_FAST = os.environ.get("ZSAT_FAST", "1") == "1"


def zsat_mm(xc, W):
    """[.., M, K] x [.., K, N] with per-product 16-bit saturation, k ascending."""
    if ZSAT_FAST and xc.is_cuda:
        from zsat_triton import zsat_mm_fast
        return zsat_mm_fast(xc, zgap(W.long()) if ZGAPON else W.long())
    Wg = (zgap(W.long()) if ZGAPON else W.long()).int()
    xi = xc.int()
    acc = torch.zeros(xc.shape[:-1] + (W.shape[-1],), dtype=torch.int32, device=xc.device)
    for k in range(xc.shape[-1]):
        acc = torch.clamp(acc + xi[..., k:k + 1] * Wg[..., k:k + 1, :], -32768, 32767)
    return acc.long()
PE_MODE = "wrap"                          # wrap | ideal | wrapsum (set from --pe-mode)


class IntPatchEmbed:
    def __init__(self, model):
        pe = model.patch_embed.proj
        qo = model.qact_embed.quantizer
        with torch.no_grad():
            if DEIT:                                              # fold Normalize(mean_c, std_c) into W and b
                Wf = pe.weight.detach().to(DEV).double()
                sd = torch.tensor(NORM_STD, dtype=torch.float64, device=DEV)
                mn = torch.tensor(NORM_MEAN, dtype=torch.float64, device=DEV)
                b = pe.bias.detach().to(DEV).double() + (Wf * ((0.5 - mn) / sd).view(1, 3, 1, 1)).sum((1, 2, 3))
                Wf = Wf * (0.5 / sd).view(1, 3, 1, 1)
                s_w = Wf.abs().amax((1, 2, 3)).clamp(min=1e-12) / 127.0
                W = clipw(torch.clamp(torch.round(Wf / s_w.view(-1, 1, 1, 1)), -128, 127))
            else:
                W = clipw(pe.quantizer.quant(pe.weight).to(DEV))  # [768,3,16,16] (CLIP127)
                s_w = pe.quantizer.scale.detach().to(DEV).double().reshape(-1)
                b = pe.bias.detach().to(DEV).double()
            self.Wt = W.reshape(W.shape[0], -1).t().contiguous().float()  # [768in, D out]
            self.Wt = a1_apply(self.Wt, 1, "patch_embed")
            colsum = W.reshape(W.shape[0], -1).double().sum(1)
            self.s_e = float(qo.scale); self.zp_e = int(qo.zero_point)
            self.lo, self.hi = qo.bit_type.lower_bound, qo.bit_type.upper_bound
            mult = (s_w / (127.5 * self.s_e)).cpu().numpy()
            M0 = np.zeros(len(mult), np.int64); SH = np.zeros(len(mult), np.int64)
            for i, mu in enumerate(mult):
                M0[i], SH[i] = m0_shift(float(mu), 15)
            self.M0 = torch.from_numpy(M0).to(DEV); self.SH = torch.from_numpy(SH).to(DEV)
            #  acc-domain bias: 0.5*colsum + b*127.5/s_w, rounded once
            self.bias_acc = torch.round(0.5 * colsum + b * 127.5 / s_w).long()
            self.cls = quant_codes(model.qact_embed, model.cls_token.detach().to(DEV))  # [1,1,768]

    def __call__(self, im):
        u = to_u8(im)                                               # uint8 pixels
        B = u.shape[0]
        pt = u.unfold(2, 16, 16).unfold(3, 16, 16)                  # [B,3,14,14,16,16]
        pt = pt.permute(0, 2, 3, 1, 4, 5).reshape(B, -1, 768)       # (c,kh,kw) order; M3ViT 8x16 = 128 patches
        self.last_pix = pt                                          # [B,196,768] u8
        acc = mm_int(pt - 128, self.Wt)                             # what the array sums
        ACC_MAX["pe"] = max(ACC_MAX["pe"], int(acc.abs().max()))
        ACC_MAX["pe_ab"] = max(ACC_MAX["pe_ab"], int((acc + self.bias_acc).abs().max()))
        if ZSAT and not ZSAT_ENC_ONLY:                              # reference design: 16-bit saturation
            ab = zsat_mm(pt - 128, self.Wt.long()) + self.bias_acc
        elif PE_MODE == "ideal":                                    # no accumulator limit
            ab = acc + self.bias_acc
        elif PE_MODE == "wrapsum":                                  # FC2-style rq_wrap:
            ab = wrapP(wrapP(acc) + self.bias_acc)                  # exact iff |acc+bias|<2^(PMACV_W-1)
        else:                                                       # plain PMACV_W-bit wrap
            ab = wrapP(acc) + self.bias_acc
        rnd = (1 << (14 + self.SH)).long()
        code = ((ab * self.M0 + rnd) >> (15 + self.SH)) + self.zp_e
        code = torch.clamp(code, self.lo, self.hi)
        return torch.cat([self.cls.expand(B, -1, -1), code], dim=1)  # [B,197,768]


def int_front(model, ipe, im, cap=None):
    """image -> layer-0 input (float on the qact1 grid), all integer:
    embed codes (qact_embed) + pos codes (qact_pos) -> PTF residual -> qact1."""
    e = ipe(im)
    pos = quant_codes(model.qact_pos, model.pos_embed.detach().to(DEV))
    pos_f = dequant(model.qact_pos, pos).expand(e.shape[0], -1, -1)
    if cap is not None:
        cap["embed_u8"] = e; cap["pos_u8"] = pos
    return ptf_residual_codes(pos_f, model.qact_pos.quantizer, e, ipe.s_e, ipe.zp_e,
                              model.qact1.quantizer, cap=cap, key="res0")


def main():
    global PE_MODE, ZSAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=FULL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--city-split", default="val", help="MTAN CityScapes split evaluated (val = 500 images)")
    #  per-image outputs for the board validation run
    ap.add_argument("--board-out", default="", help="npz: pix_u8, x_u8, logits_u8, label per val image")
    #  evaluate only val images [start, ...), for example to resume a stopped run. Valid
    #  because every image is evaluated independently and calibration is
    #  seeded (seed(0)): the HITS counts of the parts add up.
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--no-lis", action="store_true",
                    help="FQ-ViT 8/8/8: uniform 8-bit attention")
    ap.add_argument("--engine-strict", action="store_true",
                    help="floor requant + p127 probs + 8-bit h1 LUT GELU + "
                         "symmetric QKt (engine-computable golden)")
    ap.add_argument("--strict-parts", default="",
                    help="comma list: floor,symqk,p127,h1 (subset bisect)")
    ap.add_argument("--float-requant", action="store_true",
                    help="diagnostic: exact float rescale at GEMMs+QKt "
                         "(isolates the 15-bit M0/shift cost)")
    ap.add_argument("--m0-bits", type=int, default=15,
                    help="M0 mantissa bits (15 deployed; 18 fits DSP48E2 port)")
    ap.add_argument("--bias-acc", action="store_true",
                    help="add bias in accumulator domain (fine) before requant")
    ap.add_argument("--export", default="",
                    help="dump golden-v2 constants + per-stage golden tensors "
                         "for img0 to this dir (deployment reference), then exit")
    ap.add_argument("--export-img", default="0",
                    help="image exported by --export: a val index (default 0 = "
                         "every earlier export) or 'ovf' = the first val image whose "
                         "patch-embed |sum| exceeds the 22-bit PMACV range")
    ap.add_argument("--int-ln", action="store_true",
                    help="use FQ-ViT integer LayerNorm (Eq 22-34, HW-realizable) "
                         "instead of float -- the true RTL golden LN")
    ap.add_argument("--rtl-ln", action="store_true",
                    help="variant-B integer LN: PTF + Newton-rsqrt (matches\n                         wl_layernorm_v2) instead of FQ-ViT Eq22-34")
    ap.add_argument("--int-smx", action="store_true",
                    help="use the engine's integer exp-LUT softmax (8-bit p255) "
                         "instead of float softmax -- the true RTL golden softmax")
    ap.add_argument("--huang-ln", action="store_true",
                    help="variant-C integer LN: Huang et al. one-pass var + "
                         "integer DIVIDE+SQRT for 1/std (the SoA's cited method)")
    ap.add_argument("--sv-exact", action="store_true",
                    help="engine-exact attention V-path: p127 probs (FM int8) "
                         "+ clamp(V-zp) int8 (DI8MAC A-side) -- SEQ_WIRING")
    ap.add_argument("--int-res", action="store_true",
                    help="variant-C integer residual beat (PTF dual-M0 "
                         "requant, SEQ_WIRING item 5) instead of float add")
    ap.add_argument("--int-front", action="store_true",
                    help="S7: integer patch embedding + PTF residual (engine form)")
    ap.add_argument("--ref-sat", action="store_true",
                    help="S7 3(a): reference design arithmetic (16-bit per-product saturation, -128 gap)")
    ap.add_argument("--pe-mode", default="wrap", choices=["wrap", "ideal", "wrapsum"],
                    help="S7: patch-embed accumulator model")
    ap.add_argument("--int-back", action="store_true",
                    help="S7: integer final LN + IntLinear head + argmax on act_out codes")
    ap.add_argument("--shiftmax", action="store_true",
                    help="variant-C Shiftmax: Huang et al. base-2 exp + log2 "
                         "approx, division-free (the SoA's cited softmax)")
    args = ap.parse_args()

    seed(0)
    cfg = Config(ptf=True, lis=not args.no_lis, quant_method="minmax")
    model = m3vit_encoder(pretrained=True, cfg=cfg).to(DEV).eval()
    tfm = build_transform(mean=NORM_MEAN, std=NORM_STD, crop_pct=CROP_PCT)
    print(f"MODEL {MODEL}: dim {model.blocks[0].attn.num_heads * (model.blocks[0].mlp.fc1.in_features // model.blocks[0].attn.num_heads)}, heads {model.blocks[0].attn.num_heads}, mlp {model.blocks[0].mlp.fc1.out_features}, normalize {NORM_MEAN}/{NORM_STD}, crop {CROP_PCT}", flush=True)
    train_ds = CITY_TRAIN()
    train_ld = torch.utils.data.DataLoader(train_ds, batch_size=100,
                                           shuffle=True, num_workers=8,
                                           drop_last=True)
    batches = []
    for i, (im, _) in enumerate(train_ld):
        if i == 10:
            break
        batches.append(im.to(DEV))
    print(f"calibrating on {sum(b.shape[0] for b in batches)} images...",
          flush=True)
    model.model_open_calibrate()
    with torch.no_grad():
        for i, im in enumerate(batches):
            if i == len(batches) - 1:
                model.model_open_last_calibrate()
            model(im)
    model.model_close_calibrate()
    model.model_quant()
    del batches
    torch.cuda.empty_cache()

    # ---- calibrate a STATIC per-layer h1 (fc1-output) scale for the GELU
    #      LUT: deployable fixed constant, not the per-image max. Run a few
    #      calibration images through the full model, hook fc1 outputs. ----
    h1max = [1e-9] * len(model.blocks)
    _h1hooks = []
    for _li, _blk in enumerate(model.blocks):
        def _mk(i):
            def _hk(mod, inp, out):
                h1max[i] = max(h1max[i], float(out.abs().max()))
            return _hk
        if getattr(_blk.mlp, "is_moe", False):
            _blk.mlp._h1max = [1e-9] * len(_blk.mlp.experts); _blk.mlp._gmax = 1e-9
            for _e, _ex in enumerate(_blk.mlp.experts):
                def _mke(mm, e):
                    def _hk(mod, inp, out):
                        mm._h1max[e] = max(mm._h1max[e], float(out.abs().max()))
                    return _hk
                _h1hooks.append(_ex.fc1.register_forward_hook(_mke(_blk.mlp, _e)))
            def _mkg(mm):
                def _hk(mod, inp, out):
                    mm._gmax = max(mm._gmax, float(out.abs().max()))
                return _hk
            _h1hooks.append(_blk.mlp.gate.register_forward_hook(_mkg(_blk.mlp)))
        else:
            _h1hooks.append(_blk.mlp.fc1.register_forward_hook(_mk(_li)))
    _cal = CITY_TRAIN()
    _cl = torch.utils.data.DataLoader(_cal, batch_size=100, shuffle=True,
                                      num_workers=8, drop_last=True)
    with torch.no_grad():
        for _i, (_im, _) in enumerate(_cl):
            if _i == 2:
                break
            model(_im.to(DEV))
    for _h in _h1hooks:
        _h.remove()
    for _li, _blk in enumerate(model.blocks):
        _blk._s_h1 = h1max[_li] / 127.0           # static GELU-LUT input scale
        if getattr(_blk.mlp, "is_moe", False):
            _blk.mlp._s_h1 = [v / 127.0 for v in _blk.mlp._h1max]   # per expert
            _blk.mlp._s_gs = _blk.mlp._gmax / 2047.0                 # 12-bit gate score codes
    torch.cuda.empty_cache()

    # env CALIB_SAVE / CALIB_LOAD: the float calibration above rounds differently on another GPU model or on the
    #  CPU (last float32 bit, amplified by the min/max observers into M0 and s_h1). CALIB_SAVE writes the
    #  calibrated tensors and the GELU input scales to a file and exits. CALIB_LOAD still runs the pass above
    #  (same RNG stream) and then overwrites its result with the file.
    def _calib_walk():
        items = {}
        for _n, _m in model.named_modules():
            for _k, _v in vars(_m).items():
                if torch.is_tensor(_v):
                    items[f"{_n}|{_k}"] = (_m, _k)
                elif type(_v).__module__.startswith("models.ptq") and not isinstance(_v, torch.nn.Module):
                    for _k2, _v2 in vars(_v).items():
                        if torch.is_tensor(_v2):
                            items[f"{_n}|{_k}|{_k2}"] = (_v, _k2)
        return items
    if os.environ.get("CALIB_SAVE", ""):
        torch.save({"tensors": {k: getattr(o, a).detach().cpu() for k, (o, a) in _calib_walk().items()},
                    "s_h1": [_b._s_h1 for _b in model.blocks],
                    "moe": {_i: (_b.mlp._s_h1, _b.mlp._s_gs) for _i, _b in enumerate(model.blocks) if getattr(_b.mlp, "is_moe", False)}},
                   os.environ["CALIB_SAVE"])
        print(f"CALIB_SAVE: {len(_calib_walk())} tensors -> {os.environ['CALIB_SAVE']}", flush=True)
        return
    if os.environ.get("CALIB_LOAD", ""):
        _st = torch.load(os.environ["CALIB_LOAD"], map_location="cpu")
        _it = _calib_walk()
        assert set(_it) == set(_st["tensors"]), "CALIB_LOAD: tensor set differs"
        _chg = 0
        for _k, (_o, _a) in _it.items():
            _old = getattr(_o, _a)
            _new = _st["tensors"][_k].to(_old.device).type_as(_old)
            _chg += int(not torch.equal(_old, _new))
            setattr(_o, _a, _new)
        for _b, _s in zip(model.blocks, _st["s_h1"]):
            _b._s_h1 = _s
        for _i, (_sh, _sg) in _st["moe"].items():
            model.blocks[_i].mlp._s_h1, model.blocks[_i].mlp._s_gs = list(_sh), _sg
        print(f"CALIB_LOAD: {len(_it)} tensors from {os.environ['CALIB_LOAD']} ({_chg} differed from this GPU's calibration)", flush=True)

    for _li, _blk in enumerate(model.blocks):
        if getattr(_blk.mlp, "is_moe", False):
            _sl = list(_blk.mlp._s_h1); _mx = max(_sl)
            _fix = [e for e, v in enumerate(_sl) if v < 1e-6]
            if _fix:
                _blk.mlp._s_h1 = [(_mx if v < 1e-6 else v) for v in _sl]
                print(f"MOE CALIB FIX L{_li}: experts {_fix} saw no calibration token -> s_h1 = layer max {_mx:.5g}", flush=True)
    # integer exp table: exp(d/128)*65536, d in [-2047,0]
    INT_SMX = args.int_smx
    E_ = 16
    ECOUNT = {i: [0] * E_ for i in range(1, 12, 2)}
    HUANG_LN = args.huang_ln
    SHIFTMAX = args.shiftmax
    INT_RES = args.int_res
    SV_EXACT = args.sv_exact
    global RTL_LN
    RTL_LN = args.rtl_ln
    ETAB = torch.round(torch.exp(torch.arange(-2047, 1, device=DEV) / 128.0)
                       * 65536.0).long()

    # ---- engine-shaped integer Linears, wired per vit_quant.py graph ----
    global SP
    allp = {"floor", "symqk", "p127", "h1"}
    SP = allp if args.engine_strict else \
        set(p for p in args.strict_parts.split(",") if p)
    assert SP <= allp
    IntLinear.STRICT = "floor" in SP
    IntLinear.FLOAT_REQ = args.float_requant
    IntLinear.MB = args.m0_bits
    IntLinear.BIAS_ACC = args.bias_acc
    if args.int_ln:                    # FQ-ViT integer LayerNorm (Eq 22-34)
        for blk in model.blocks:       # in the encoder layers;
            blk.norm1.mode = "int"     # the final model.norm stays float
            blk.norm2.mode = "int"
    H = model.blocks[0].attn.num_heads; DH = model.blocks[0].mlp.fc1.in_features // H   # ViT-B 12x64, DeiT-S 6x64
    IL = []
    for li_, blk in enumerate(model.blocks):
        a, m = blk.attn, blk.mlp
        d = {}
        for nm_, args_ in (("qkv", (a.qkv, blk.qact1, a.qact1)), ("proj", (a.proj, a.qact2, a.qact3))):
            IntLinear.TAG = f"L{li_:02d}_{nm_}"; d[nm_] = IntLinear(*args_)
        blk._li = li_
        if getattr(m, "is_moe", False):
            d["efc2"] = []
            for _e, _ex in enumerate(m.experts):
                IntLinear.TAG = f"L{li_:02d}_e{_e:02d}_fc2"
                d["efc2"].append(IntLinear(_ex.fc2, _ex.qact1, m.qact2, wrap_md=True))
            IL.append(d)
            continue
        IntLinear.TAG = f"L{li_:02d}_fc2"; d["fc2"] = IntLinear(m.fc2, m.qact1, m.qact2, wrap_md=True)
        d["fc1"] = None                     # GELU sits on fc1 float output
        IL.append(d)
        f1_ = m.fc1                         # fc1 codes are built per forward: census + flip ONCE here
        Wq_ = clipw(f1_.quantizer.quant(f1_.weight)).t().contiguous().float()
        blk._fc1_Wq = a1_apply(Wq_.to(DEV), 1, f"L{li_:02d}_fc1")
    IntLinear.TAG = "head"

    ROUTE = {}                                    # li -> int top-2 [B, N, 2] of the last batch (routing agreement)

    def moe_int(blk, m, il, h2c, LN2Q, cap=None):
        """integer MoE layer: gate/top-2/softmax/combine = PS integer ops, experts = PL FFN on packed tokens."""
        s_ln, zp3 = float(LN2Q.scale), int(LN2Q.zero_point)
        if not hasattr(m, "_int"):
            g, bt = blk.norm2.weight, blk.norm2.bias
            Wg, s_wg, bg = _fold_weights(m.gate, g, bt)                    # [16,192] int, per-row scale, folded bias
            gM0 = torch.zeros(E_, dtype=torch.long, device=DEV); gSH = torch.zeros_like(gM0)
            for e in range(E_):
                gM0[e], gSH[e] = m0_shift(s_ln * float(s_wg[e]) / m._s_gs, hw=False)   # PS (A53)
            ex_ = []
            for e, ex in enumerate(m.experts):
                Wq, s_w1, B1 = _fold_weights(ex.fc1, g, bt)
                b1q = torch.round(B1 / (s_ln * s_w1)).long()
                hM0 = torch.zeros(s_w1.numel(), dtype=torch.long, device=DEV); hSH = torch.zeros_like(hM0)
                for ci, mu in enumerate((s_ln * s_w1 / m._s_h1[e]).cpu().numpy()):
                    hM0[ci], hSH[ci] = m0_shift(float(mu))
                ex_.append((Wq.t().contiguous().float(), Wq.sum(1).long(), b1q, hM0, hSH))
            qo, qy = m.qact2.quantizer, m.qact3.quantizer
            s_o, zp_o, s_y, zp_y = float(qo.scale), int(qo.zero_point), float(qy.scale), int(qy.zero_point)
            cM0, cSH = m0_shift(s_o / (32768.0 * s_y), hw=False)                 # PS (A53)
            etab = torch.round(65536.0 * torch.exp(-torch.arange(0, 4096, device=DEV, dtype=torch.float64) * m._s_gs)).long()
            m._int = dict(Wg=Wg.t().contiguous().float(), gcol=Wg.sum(1).long(), gb=torch.round(bg / (s_ln * s_wg)).long(),
                          gM0=gM0, gSH=gSH, ex=ex_, zp_o=zp_o, s_y=s_y, zp_y=zp_y, cM0=cM0, cSH=cSH, etab=etab)
        P = m._int
        B, N, _ = h2c.shape
        hf = h2c.reshape(-1, h2c.shape[-1])
        # ---- PS: gate scores (int32 acc of (h2c - zp3) Wg + folded bias) -> 12-bit codes
        accg = mm_int(hf - zp3, P["Wg"]) + P["gb"]
        sc = torch.clamp((accg * P["gM0"] + (1 << (14 + P["gSH"]))) >> (15 + P["gSH"]), -2048, 2047)
        key = sc * 16 + (E_ - 1 - torch.arange(E_, device=DEV))            # ties -> lower index first
        ti = torch.topk(key, 2, dim=-1).indices                              # [T, 2], descending
        d_ = torch.clamp(sc.max(-1, keepdim=True).values - sc, 0, 4095)
        ev = P["etab"][d_]                                                   # [T, 16]
        wq = (ev.gather(-1, ti) << 15) // ev.sum(-1, keepdim=True)           # Q15 top-2 weights
        # ---- PL: experts on their packed tokens; codes on the shared qact2 grid
        acc_y = torch.zeros(hf.shape[0], hf.shape[1], dtype=torch.long, device=DEV)
        for e in range(E_):
            rows, slot = (ti == e).nonzero(as_tuple=True)
            if rows.numel() == 0:
                continue
            Wt, col, b1q, hM0, hSH = P["ex"][e]
            x_ = hf[rows]
            acc1 = wrapP(mm_int(x_ - 128, Wt)) + (128 - zp3) * col           # PMACV field of the array + requant-side unfold
            hcode = torch.clamp((((acc1 + b1q) * hM0 + (1 << (14 + hSH))) >> (15 + hSH)), -128, 127)
            gl = m.experts[e].act((hcode.double() * m._s_h1[e]).float())    # GELU LUT (256 entries per expert)
            gc = quant_codes(m.experts[e].qact1, gl)
            oc = il["efc2"][e](gc)                                           # [n_e, 192] codes, shared s_o / zp_o
            if cap is not None:
                cap.setdefault("moe_ex", {})[e] = (rows, gc, oc)
            # ---- PS combine: Q15 weight x (o - zp_o), summed over the two experts of the token
            acc_y.index_add_(0, rows, wq[rows, slot, None] * (oc.long() - P["zp_o"]))
        yc = torch.clamp(((acc_y * P["cM0"] + (1 << (14 + P["cSH"]))) >> (15 + P["cSH"])) + P["zp_y"], 0, 255)
        ROUTE[blk._li] = ti.reshape(B, N, 2)
        for e in range(E_):
            ECOUNT[blk._li][e] += int((ti == e).sum())
        if cap is not None:
            cap["moe_sc"], cap["moe_ti"], cap["moe_w"], cap["moe_y"] = sc, ti, wq, yc
        return yc.reshape(B, N, -1), P["s_y"], P["zp_y"]

    def block_forward(blk, il, x_f, last_q, cap=None):
        a, m = blk.attn, blk.mlp
        # LN1 (QIntLayerNorm integer path) -> qact1 codes
        if HUANG_LN and GFOLD:
            hc, zq1 = huang_ln_codes(x_f, last_q, blk.qact1.quantizer,
                                     blk.norm1.weight, blk.norm1.bias, fold_key=("ln1", blk._li))
            if not getattr(il["qkv"], "_folded", False):
                fold_intlinear(il["qkv"], a.qkv, blk.norm1.weight, blk.norm1.bias, zq1)
        elif HUANG_LN:
            hc = huang_ln_codes(x_f, last_q, blk.qact1.quantizer,
                                blk.norm1.weight, blk.norm1.bias)
        elif RTL_LN:
            hc = rtl_ln_codes(x_f, last_q, blk.qact1.quantizer,
                              blk.norm1.weight, blk.norm1.bias)
        else:
            h = blk.norm1(x_f, last_q, blk.qact1.quantizer)
            hc = quant_codes(blk.qact1, h)
        if cap is not None:
            cap["ln1"] = hc
        # QKV int linear -> attn.qact1 codes
        il["qkv"].noclamp = (os.environ.get("ZP128CAP", "0") == "1")
        qkvc = il["qkv"](hc)
        B, N = qkvc.shape[0], qkvc.shape[1]
        qkv = qkvc.reshape(B, N, 3, H, DH).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if cap is not None:
            cap["Q"], cap["K"], cap["V"] = q, k, v
        aq = a.qact1.quantizer
        s_a, zp_a = float(aq.scale), int(aq.zero_point)
        # QKt integer with zp folds -> qact_attn1 codes (engine M0/shift)
        attn_q = a.qact_attn1.quantizer
        mult = s_a * s_a * a.scale / float(attn_q.scale)
        M0, SH = m0_shift(mult, IntLinear.MB)
        if "symqk" in SP:
            # symmetric q/k: recentre the codes once (signed path of the array, no runtime zp sums) and
            # saturate to int8: [-128,127] with --sv-exact (the hardware stores clamp(c-zp,-128,127)),
            # else [-127,127].
            lo_qk = -128 if SV_EXACT else -127
            qs = torch.clamp(q - zp_a, lo_qk, 127)
            ks = torch.clamp(k - zp_a, lo_qk, 127)
            # -128 census: record the K/V zero point and the lowest K and V codes once per layer
            # (a -128 operand needs code = zp_a-128 >= 0)
            if blk._li not in N128.setdefault("zp", {}):
                N128["zp"][blk._li] = zp_a
            N128.setdefault("kmin", {})[blk._li] = min(N128.get("kmin", {}).get(blk._li, 999), int(k.min()))
            N128.setdefault("vmin", {})[blk._li] = min(N128.get("vmin", {}).get(blk._li, 999), int(v.min()))
            # -128 census: K^T weight side, pairs = adjacent TOKENS (dim 2 of [B,H,N,DH])
            n128, trig, a2, mask = neg128_pairs(ks, 2)
            N128["K"][blk._li] += torch.tensor([n128, trig, a2]); N128["Kel"] += int(ks.numel())
            if NEG128 == "a1_8bit" and trig:
                ks = torch.where(mask, torch.full_like(ks, 128), ks)
            if ZSAT:
                acc = zsat_mm(qs.long(), ks.long().transpose(-1, -2))
            else:
                acc = wrapP((qs.float() @ ks.float().transpose(-1, -2)).long())
        else:
            scr = (q.float() @ k.float().transpose(-1, -2)).long()
            rs = q.sum(-1, keepdim=True)                  # [B,H,N,1]
            cs = k.sum(-1, keepdim=True).transpose(-1, -2)
            acc = scr - zp_a * (rs + cs) + DH * zp_a * zp_a
        if IntLinear.FLOAT_REQ:
            code = (torch.round(acc.double() * mult).long()
                    + int(attn_q.zero_point))
        else:
            mb = IntLinear.MB
            code = ((acc * M0 + (1 << (mb - 1 + SH))) >> (mb + SH)) \
                + int(attn_q.zero_point)
        code = torch.clamp(code, attn_q.bit_type.lower_bound,
                           attn_q.bit_type.upper_bound)
        attn_f = (code - int(attn_q.zero_point)).double() * float(attn_q.scale)
        if SHIFTMAX:
            # division-free base-2 softmax of the accelerator; probabilities on the 0..SMX_PMAX scale
            probs = shiftmax_probs(code, float(attn_q.scale), pmax=SMX_PMAX)
            if ERRSTAT:
                pf = torch.softmax(code.double() * float(attn_q.scale), dim=-1)
                _err_acc("sm255", torch.round(probs * 255) - torch.round(pf * 255))
                p128 = shiftmax_probs(code, float(attn_q.scale), pmax=128)
                _err_acc("sm128", torch.round(p128 * 128) - torch.round(pf * 128))
            if cap is not None:
                cap["attn_code"] = code          # softmax INPUT codes (uint8)
                cap["attn_acc"] = acc            # RAW QKt accumulators
                cap["attn_rq"] = (M0, SH, int(attn_q.zero_point))  # score requant
        elif INT_SMX:
            # FQ-ViT i-exp integer softmax (Alg 1, 2nd-order poly) then
            # 8-bit uniform probs (0..255).
            exp_int, exp_sum = a.log_int_softmax.int_softmax(
                attn_f.float(), a.qact_attn1.quantizer.scale)
            probs_real = exp_int.double() / exp_sum.double()
            probs = torch.round(probs_real * 255.0).clamp(0, 255) / 255.0
        else:
            # FQ-ViT LIS (log-int-softmax; probs@V = BitShift per its Eq 43-44)
            probs = a.log_int_softmax(attn_f.float(),
                                      a.qact_attn1.quantizer.scale)
            if "p127" in SP:              # probabilities rounded to 0..127
                probs = torch.round(probs * 127.0).clamp(0, 127) / 127.0
        if SV_EXACT:
            # integer SV: integer probs (0..SMX_PMAX) x int8 (V-zp) accumulate, then
            # the M0/shift requant (round, +zp) -- not float division.
            pv = torch.round(probs * float(SMX_PMAX)).long()    # integer probabilities (SMX_PMAX scale)
            v9 = torch.clamp(v - zp_a, -128, 127).long()        # A-side int8
            # -128 census: V weight side, pairs = adjacent head DIMS (dim 3 of [B,H,N,DH])
            n128, trig, a2, mask = neg128_pairs(v9, 3)
            N128["V"][blk._li] += torch.tensor([n128, trig, a2]); N128["Vel"] += int(v9.numel())
            if NEG128 == "a1_8bit" and trig:
                v9 = torch.where(mask, torch.full_like(v9, 128), v9)
            if ZSAT:
                accv = zsat_mm(pv, v9) if CENTER else \
                    zsat_mm(pv - 128, v9) + 128 * v9.sum(-2, keepdim=True)
            else:
                accv = wrapP((pv.double() @ v9.double()).long())    # exact int, PMACV_W field
            q2 = a.qact2.quantizer
            multc = s_a / (float(SMX_PMAX) * float(q2.scale))
            cM0, cSH = m0_shift(multc)
            ccode = ((accv * cM0 + (1 << (14 + cSH))) >> (15 + cSH))                 + int(q2.zero_point)
            cc = torch.clamp(ccode, 0, 255).transpose(1, 2).reshape(B, N, -1)
        else:
            v_f = (v - zp_a).double() * s_a
            ctx = (probs.double() @ v_f).transpose(1, 2).reshape(B, N, -1)
            cc = quant_codes(a.qact2, ctx)
        # proj int linear -> attn.qact3 codes -> residual add (scale-aware)
        pc = il["proj"](cc)
        if cap is not None:
            cap["probs"], cap["ctx"], cap["attn_out"] = \
                torch.round(probs * float(SMX_PMAX)).clamp(0, SMX_PMAX), cc, pc   # SMX_PMAX scale
        if INT_RES:
            x_f = ptf_residual_codes(x_f, last_q, pc, il["proj"].s_y,
                                     il["proj"].zp_y, blk.qact2.quantizer,
                                     cap=cap, key="res1")
        else:
            x_f = blk.qact2(x_f + dequant(a.qact3, pc).float())
        # LN2 -> qact3 codes -> fc1 (int acc, float GELU per FQ-ViT graph)
        LN2Q = blk.qact3.quantizer
        if HUANG_LN and GFOLD:
            h2c, LN2Q = huang_ln_codes(x_f, blk.qact2.quantizer, blk.qact3.quantizer,
                                       blk.norm2.weight, blk.norm2.bias, fold_key=("ln2", blk._li))
            if not hasattr(blk, "_f1fold") and not getattr(m, "is_moe", False):
                _Wq, _sw, _bf = _fold_weights(m.fc1, blk.norm2.weight, blk.norm2.bias)
                blk._f1fold = (_Wq.t().contiguous().float(), _sw, _bf)
        elif HUANG_LN:
            h2c = huang_ln_codes(x_f, blk.qact2.quantizer, blk.qact3.quantizer,
                                 blk.norm2.weight, blk.norm2.bias)
        elif RTL_LN:
            h2c = rtl_ln_codes(x_f, blk.qact2.quantizer, blk.qact3.quantizer,
                               blk.norm2.weight, blk.norm2.bias)
        else:
            h2 = blk.norm2(x_f, blk.qact2.quantizer, blk.qact3.quantizer)
            h2c = quant_codes(blk.qact3, h2)
        if getattr(m, "is_moe", False):
            assert GFOLD and HUANG_LN and SV_EXACT and "h1" in SP and INT_RES, "MoE path = deployed configuration only"
            if cap is not None:
                cap["ln2"] = h2c
            yc, s_y, zp_y = moe_int(blk, m, il, h2c, LN2Q, cap)
            return ptf_residual_codes(x_f, blk.qact2.quantizer, yc, s_y, zp_y, blk.qact4.quantizer, cap=cap, key="res2")
        f1 = m.fc1
        if GFOLD:
            Wq, s_w1, B1 = blk._f1fold
        else:
            Wq = blk._fc1_Wq                                   # -128 census / a1_8bit applied at setup
            s_w1 = f1.quantizer.scale.to(DEV).double().reshape(-1)
            B1 = f1.bias.double() if f1.bias is not None else None
        zp3 = int(LN2Q.zero_point)
        fold1 = ((128 - zp3) * Wq.double().sum(dim=0)).long()
        acc1e = (zsat_mm(h2c - zp3, Wq.long()) - fold1 if CENTER else zsat_mm(h2c - 128, Wq.long())) if ZSAT else \
            wrapP(mm_int(h2c - 128, Wq))                   # PMACV field of the array
        acc1 = acc1e + fold1                               # requant-side unfold
        del zp3
        f1_f = acc1.double() * (float(LN2Q.scale) * s_w1) \
            + (B1 if B1 is not None else 0.0)
        if "h1" in SP:                    # GELU table: h1 as 8-bit codes
            s_h1 = getattr(blk, "_s_h1", None)   # STATIC calibrated scale
            if s_h1 is None:                     # fallback (uncalibrated)
                s_h1 = float((f1_f.abs().amax() / 127.0).clamp(min=1e-9))
            if SV_EXACT:
                # integer FC1: requant acc1 -> h1 codes via M0/shift
                # (acc-domain bias, round, zp_out=128 offset-binary u8).
                sw1 = s_w1
                b1q = torch.round((B1 if B1 is not None
                                   else torch.zeros(1).double().to(DEV))
                                  / (float(LN2Q.scale) * sw1)
                                  ).long()
                h1M0 = torch.zeros(sw1.numel(), dtype=torch.long, device=DEV)
                h1SH = torch.zeros_like(h1M0)
                mults = (float(LN2Q.scale) * sw1
                         / s_h1).cpu().numpy()
                for ci, mu in enumerate(mults):
                    m_, s_ = m0_shift(float(mu))
                    h1M0[ci], h1SH[ci] = m_, s_
                hcode = (((acc1 + b1q) * h1M0 + (1 << (14 + h1SH)))
                         >> (15 + h1SH))
                hcode = torch.clamp(hcode, -128, 127)   # zp128 u8 domain
                f1_f = hcode.double() * s_h1
            else:
                f1_f = torch.clamp(torch.round(f1_f / s_h1), -127, 127) * s_h1
        g = m.act(f1_f.float())
        gc = quant_codes(m.qact1, g)
        # fc2 int linear -> mlp.qact2 codes -> residual add
        f2c = il["fc2"](gc)
        if cap is not None:
            cap["ln2"], cap["h1g"], cap["fc2"] = h2c, gc, f2c
        if INT_RES:
            x_f = ptf_residual_codes(x_f, blk.qact2.quantizer, f2c,
                                     il["fc2"].s_y, il["fc2"].zp_y,
                                     blk.qact4.quantizer,
                                     cap=cap, key="res2")
        else:
            x_f = blk.qact4(x_f + dequant(m.qact2, f2c).float())
        return x_f

    # ---- front hook: capture blocks input, abort ----
    cap = {}

    class _Stop(Exception):
        pass

    def grab(mod, args_):
        cap["x"] = args_[0].detach()
        raise _Stop

    model.blocks[0].register_forward_pre_hook(grab)

    # ---- export mode: dump constants + per-stage tensors of one image (golden_v2.npz), exit ----
    ZSAT = args.ref_sat
    print(f"CHECKS flags: CLIP127={int(CLIP127)} CENTER={int(CENTER)} ZGAP={int(ZGAPON)} ZSAT_SCOPE={'enc' if ZSAT_ENC_ONLY else 'all'} NEG128={NEG128} ZSAT={int(ZSAT)}", flush=True)
    print(f"LN widths: LN10={LN10} ({'[28] 10 significant bits' if LN10 == 'both' else 'see header'});  softmax exp: SMX28={SMX28} ({'[28] ceil' if SMX_VSH == 0 else 'variant-C floor, 1+0.5v'});  LN round: {'nearest' if LNRND else 'truncate (variant C)'};  softmax scale 0..{SMX_PMAX};  PMACV {PMACV_W}-bit", flush=True)
    if ZSAT:
        print("ARITHMETIC: reference design (16-bit per-product saturation, -128 gap)"
              f"  [{'fused Triton kernel' if ZSAT_FAST and DEV.type == 'cuda' else 'reference loop'}]", flush=True)
    if args.export:
        outdir = args.export
        os.makedirs(outdir, exist_ok=True)
        if GFOLD:
            #  calibrate the folded LN scales EXACTLY as the evaluation does (the GFOLD block before the validation
            #  loop: same 64 train images, drawn at the same point of the seeded RNG stream -- nothing between
            #  the h1 calibration and here consumes RNG), so the exported constants are the evaluated ones.
            #  Folds Q/K/V (fold_intlinear) and FC1 (blk._f1fold) on the way; the head is folded below.
            _ipe_c = IntPatchEmbed(model) if args.int_front else None
            _cim = next(iter(torch.utils.data.DataLoader(CITY_TRAIN(),
                                                         batch_size=64, shuffle=True, num_workers=4)))[0].to(DEV)
            with torch.no_grad():
                if args.int_front:
                    xc_ = int_front(model, _ipe_c, _cim)
                else:
                    try:
                        model(_cim)
                    except _Stop:
                        pass
                    xc_ = cap["x"]
                for li_c, blk_c in enumerate(model.blocks):
                    lq_c = model.qact1.quantizer if li_c == 0 else model.blocks[li_c - 1].qact4.quantizer
                    xc_ = block_forward(blk_c, IL[li_c], xc_, lq_c)
                huang_ln_codes(xc_[:, :1, :], model.blocks[-1].qact4.quantizer, model.qact2.quantizer,
                               model.norm.weight, model.norm.bias, fold_key=("lnf",))
            del _cim, _ipe_c, xc_; torch.cuda.empty_cache()
            print(f"GFOLD calibrated {len(ZFOLD)} LN outputs (pct {GFOLD_PCT}) for the export", flush=True)
        val0 = CityNpy(os.path.join(CITY, "val"))     # MTAN CityScapes val
        if args.export_img == "ovf":                 # an image that needs the 24-bit PMACV field
            ipe_s = IntPatchEmbed(model)
            lim = (1 << 21) - 1
            idx, mx = -1, 0
            with torch.no_grad():
                for i in range(len(val0)):
                    im = val0[i][0].unsqueeze(0).to(DEV)
                    u = to_u8(im)
                    pt = u.unfold(2, 16, 16).unfold(3, 16, 16)
                    pt = pt.permute(0, 2, 3, 1, 4, 5).reshape(1, 196, 768)
                    mx = int(mm_int(pt - 128, ipe_s.Wt).abs().max())
                    if mx > lim:
                        idx = i
                        break
            assert idx >= 0, "no image with a 22-bit patch-embed overflow"
            del ipe_s
            print(f"export image: val index {idx} = first 22-bit patch-embed overflow "
                  f"(max|acc| {mx} > {lim})", flush=True)
        else:
            idx = int(args.export_img)
        EXPORT_IDX = idx
        im0 = val0[idx][0].unsqueeze(0).to(DEV)      # the exported image
        try:
            with torch.no_grad():
                model(im0)
        except _Stop:
            pass
        x = cap["x"]
        store = {}
        if args.int_front:
            PE_MODE = args.pe_mode
            ipe0 = IntPatchEmbed(model)
            fcap = {}
            with torch.no_grad():
                x = int_front(model, ipe0, im0, cap=fcap)
            cap["x"] = x
            rr = fcap["res0"]
            store["F_pix_u8"] = ipe0.last_pix[0].to(torch.int32).cpu().numpy()      # [196,768]
            store["F_pe_Wcodes"] = ipe0.Wt.t().to(torch.int8).cpu().numpy()        # [768,768]
            store["F_pe_M0"] = ipe0.M0.cpu().numpy(); store["F_pe_SH"] = ipe0.SH.cpu().numpy()
            store["F_pe_bias_acc"] = ipe0.bias_acc.cpu().numpy()
            store["F_pe_zp_out"] = ipe0.zp_e
            store["F_embed_u8"] = fcap["embed_u8"][0].to(torch.int32).cpu().numpy() # [197,768]
            store["F_pos_u8"] = fcap["pos_u8"][0].to(torch.int32).cpu().numpy()     # [197,768]
            store["F_res0_consts"] = np.array([rr["M0a"], rr["M0b"], rr["TS"],
                                               rr["zpo"], rr["zpy"], rr["zpn"]], np.int64)
            store["F_res0_ao"] = rr["ao"].cpu().numpy(); store["F_res0_an"] = rr["an"].cpu().numpy()
            store["F_res0_new_u8"] = rr["new_u8"][0].to(torch.int32).cpu().numpy()
            print(f"S7 front exported: pe max|acc| {ACC_MAX['pe']} (pe_mode={PE_MODE})", flush=True)

        def alpha_of(q):
            """PTF per-channel alpha from a quantizer's per-channel scale:
            scale_c = base * 2^alpha_c, alpha in {0..K}."""
            sc = q.scale.detach().double().reshape(-1)
            base = sc.min()
            a = torch.round(torch.log2(sc / base)).long()
            return a.cpu().numpy(), float(base)

        with torch.no_grad():
            for li, blk in enumerate(model.blocks):
                last_q = model.qact1.quantizer if li == 0 else \
                    model.blocks[li - 1].qact4.quantizer
                cp = {}
                x = block_forward(blk, IL[li], x, last_q, cap=cp)
                il = IL[li]
                L = {}
                # per-GEMM static constants (the deployable requant map)
                MOE_ = getattr(blk.mlp, "is_moe", False)
                for nm, obj in ((("qkv", il["qkv"]), ("proj", il["proj"])) if MOE_ else
                                (("qkv", il["qkv"]), ("proj", il["proj"]), ("fc2", il["fc2"]))):
                    L[f"{nm}_Wcodes"] = obj.Wt.t().to(torch.int8).cpu().numpy()
                    L[f"{nm}_M0"] = obj.M0.cpu().numpy()
                    L[f"{nm}_SH"] = obj.SH.cpu().numpy()
                    L[f"{nm}_bias_acc"] = obj.bias_acc.cpu().numpy()
                    L[f"{nm}_zp_in"] = obj.zp_x
                    L[f"{nm}_zp_out"] = obj.zp_y
                # PTF per-channel alpha for the two LN inputs
                a1, b1 = alpha_of(last_q)
                a2, b2 = alpha_of(blk.qact2.quantizer)
                L["ln1_ptf_alpha"], L["ln1_ptf_base"] = a1, b1
                L["ln2_ptf_alpha"], L["ln2_ptf_base"] = a2, b2
                L["ln1_gamma"] = blk.norm1.weight.detach().cpu().numpy()
                L["ln1_beta"] = blk.norm1.bias.detach().cpu().numpy()
                L["ln2_gamma"] = blk.norm2.weight.detach().cpu().numpy()
                L["ln2_beta"] = blk.norm2.bias.detach().cpu().numpy()
                # fc1 (handled inline; dump its static constants)
                if not MOE_:
                    f1 = blk.mlp.fc1
                    L["fc1_Wcodes"] = f1.quantizer.quant(f1.weight).to(
                        torch.int8).cpu().numpy()
                    L["fc1_s_w"] = f1.quantizer.scale.detach().double().cpu().numpy()
                    L["fc1_bias"] = (f1.bias.detach().cpu().numpy()
                                     if f1.bias is not None else 0)
                L["fc1_s_x"] = float(blk.qact3.quantizer.scale)
                L["fc1_zp_x"] = int(blk.qact3.quantizer.zero_point)
                # attention / softmax constants
                L["s_h1"] = float(getattr(blk, "_s_h1", 0.0)) if not MOE_ else 0.0
                L["proj_s_x"] = float(blk.attn.qact2.quantizer.scale)
                L["qkv_s_x"] = float(blk.qact1.quantizer.scale)  # LN1 OUT scale
                if not MOE_:
                    L["gout_s"] = float(blk.mlp.qact1.quantizer.scale)
                    L["gout_zp"] = int(blk.mlp.qact1.quantizer.zero_point)
                L["attn_s_qk"] = float(blk.attn.qact1.quantizer.scale)
                L["attn_zp_qk"] = int(blk.attn.qact1.quantizer.zero_point)
                L["attn_qk_scale"] = float(blk.attn.scale)
                L["attn_prob_s"] = float(blk.attn.qact_attn1.quantizer.scale)
                L["attn_prob_zp"] = int(blk.attn.qact_attn1.quantizer.zero_point)
                if GFOLD:
                    #  gamma fold: the LNs emit z on their own scale (ZFOLD); qkv above is already the folded
                    #  IntLinear; FC1 = blk._f1fold (W' re-quantized per channel, b' = b + W.beta)
                    zq1, zq2 = ZFOLD[("ln1", li)], ZFOLD[("ln2", li)]
                    L["ln1_fold_s"], L["ln1_fold_zp"] = float(zq1.scale), int(zq1.zero_point)
                    L["ln2_fold_s"], L["ln2_fold_zp"] = float(zq2.scale), int(zq2.zero_point)
                    L["qkv_s_x"] = float(zq1.scale)
                    L["fc1_s_x"] = float(zq2.scale)
                    L["fc1_zp_x"] = int(zq2.zero_point)
                    if not MOE_:
                        Wf1, sw1f, bf1 = blk._f1fold
                        L["fc1_Wcodes"] = Wf1.t().to(torch.int8).cpu().numpy()          # [3072,768]
                        L["fc1_s_w"] = sw1f.cpu().numpy()
                        L["fc1_bias"] = bf1.cpu().numpy()
                # per-stage integer tensors of the exported image for the TB bit-exact check
                for st in ("ln1", "Q", "K", "V", "probs", "ctx", "attn_out",
                           "ln2", "h1g", "fc2"):
                    if st not in cp:                 # MoE layers: no h1g / fc2
                        continue
                    v = cp[st]
                    store[f"L{li}_golden_{st}"] = \
                        v.detach().to(torch.int32).cpu().numpy()
                for rk in ("res1", "res2"):          # residual TB data
                    if rk in cp:
                        rr = cp[rk]
                        for f_ in ("old_u8", "y_u8", "new_u8"):
                            store[f"L{li}_{rk}_{f_}"] = \
                                rr[f_].to(torch.int16).cpu().numpy()
                        store[f"L{li}_{rk}_consts"] = np.array(
                            [rr["M0a"], rr["M0b"], rr["TS"],
                             rr["zpo"], rr["zpy"], rr["zpn"]], np.int64)
                        store[f"L{li}_{rk}_ao"] = rr["ao"].cpu().numpy()
                        store[f"L{li}_{rk}_an"] = rr["an"].cpu().numpy()
                for kk, vv in L.items():
                    store[f"L{li}_{kk}"] = vv
                _ar = torch.arange(-128, 128, device=DEV).double()        # u8 index - 128 = h1 code
                if not MOE_:
                    store[f"L{li}_gelu_lut"] = quant_codes(blk.mlp.qact1, blk.mlp.act((_ar * blk._s_h1).float())).cpu().numpy()
                else:
                    mm = blk.mlp; P_ = mm._int
                    zq2_ = ZFOLD[("ln2", li)]
                    S_ = lambda k, v: store.__setitem__(f"L{li}_{k}", v)
                    S_("moe", 1); S_("zp3", int(zq2_.zero_point)); S_("ln2_s", float(zq2_.scale))
                    S_("gate_W", P_["Wg"].t().round().long().cpu().numpy())           # [16,192]
                    S_("gate_b", P_["gb"].cpu().numpy()); S_("gate_M0", P_["gM0"].cpu().numpy())
                    S_("gate_SH", P_["gSH"].cpu().numpy()); S_("gate_s", float(mm._s_gs))
                    S_("etab", P_["etab"].cpu().numpy()); S_("comb_M0", int(P_["cM0"])); S_("comb_SH", int(P_["cSH"]))
                    S_("zp_o", int(P_["zp_o"])); S_("zp_y", int(P_["zp_y"]))
                    for e_ in range(len(mm.experts)):
                        Wt_, col_, b1q_, hM0_, hSH_ = P_["ex"][e_]
                        f2_ = il["efc2"][e_]
                        S_(f"e{e_}_w1", Wt_.t().round().long().cpu().numpy())                # [384,192]
                        S_(f"e{e_}_b1", b1q_.cpu().numpy()); S_(f"e{e_}_h1M0", hM0_.cpu().numpy())
                        S_(f"e{e_}_h1SH", hSH_.cpu().numpy()); S_(f"e{e_}_s_h1", float(mm._s_h1[e_]))
                        S_(f"e{e_}_lut", quant_codes(mm.experts[e_].qact1,
                                                     mm.experts[e_].act((_ar * mm._s_h1[e_]).float())).cpu().numpy())
                        S_(f"e{e_}_w2", f2_.Wt.t().round().long().cpu().numpy())               # [192,384]
                        S_(f"e{e_}_M0", f2_.M0.cpu().numpy()); S_(f"e{e_}_SH", f2_.SH.cpu().numpy())
                        S_(f"e{e_}_bias_acc", f2_.bias_acc.cpu().numpy())
                        S_(f"e{e_}_zp_in", int(f2_.zp_x)); assert int(f2_.zp_y) == int(P_["zp_o"])
                    S_("moe_sc", cp["moe_sc"].cpu().numpy()); S_("moe_ti", cp["moe_ti"].cpu().numpy())
                    S_("moe_w", cp["moe_w"].cpu().numpy()); S_("moe_y", cp["moe_y"].cpu().numpy())
                    for e_, (r_, g_, o_) in cp["moe_ex"].items():
                        S_(f"e{e_}_rows", r_.cpu().numpy()); S_(f"e{e_}_gc", g_.cpu().numpy())
                        S_(f"e{e_}_oc", o_.cpu().numpy())
                    print(f"L{li} MoE exported: active experts {sorted(cp['moe_ex'])} "
                          f"tokens {[int(cp['moe_ex'][e_][0].numel()) for e_ in sorted(cp['moe_ex'])]}", flush=True)
                # ---- layer-0 LN1 real-data RTL TB vectors (.mem) ----
                if li == 0 and HUANG_LN and not GFOLD:     # unit-TB data (gamma-path LN constants)
                    mdir = os.path.join(outdir, "ln1_real")
                    os.makedirs(mdir, exist_ok=True)
                    Dloc = 768; NT = cp["ln1"].shape[1]
                    in_scale = last_q.scale.detach().to(DEV).double().reshape(-1)
                    xin = cap["x"].double()[0]                      # [NT,768] ln1 input
                    code = torch.round(xin / in_scale).long()
                    print(f"LN1 real code range [{code.min().item()},{code.max().item()}]",
                          flush=True)
                    code_i8 = code.clamp(-256, 255)                  # 9-bit signed tok
                    alp = torch.from_numpy(a1).to(DEV).long()        # [768]
                    gq = torch.round(torch.from_numpy(L["ln1_gamma"]).to(DEV).double()*4096).long()
                    bq = torch.round(torch.from_numpy(L["ln1_beta"]).to(DEV).double()*4096).long()
                    s_out = float(blk.qact1.quantizer.scale)
                    zp = int(blk.qact1.quantizer.zero_point)
                    m0v, shv = m0_shift(1.0/(4096.0*s_out))
                    gln = cp["ln1"][0].to(torch.int64)               # [NT,768] uint8 expected

                    def wmem(fn, arr, width):
                        mask = (1 << width) - 1
                        with open(os.path.join(mdir, fn), "w") as f:
                            for v in np.asarray(arr, np.int64).ravel():
                                f.write(f"{int(v) & mask:0{(width+3)//4}x}\n")
                    # per-channel consts replicated across NT tokens (TB reads NT*D)
                    tok_f = code_i8.cpu().numpy()                    # [NT,768]
                    al_f  = np.tile(alp.cpu().numpy(), (NT, 1))
                    g_f   = np.tile(gq.cpu().numpy(),  (NT, 1))
                    b_f   = np.tile(bq.cpu().numpy(),  (NT, 1))
                    wmem("tok.mem",   tok_f, 9)
                    wmem("alpha.mem", al_f, 2)
                    wmem("gamma.mem", g_f, 18)
                    wmem("beta.mem",  b_f, 32)
                    wmem("m0.mem",    np.full(NT, m0v), 16)
                    wmem("sh.mem",    np.full(NT, shv), 6)
                    wmem("zp.mem",    np.full(NT, zp), 16)
                    wmem("exp.mem",   gln.cpu().numpy(), 8)
                    # raw buf_x content (uint8 codes) + shared input zp: the
                    # sequencer stores u8 and recenters u8-zp_in at the LN feed
                    zp_in = int(last_q.zero_point)
                    wmem("u8.mem", (code_i8 + zp_in).cpu().numpy(), 8)
                    with open(os.path.join(mdir, "zpin.txt"), "w") as f:
                        f.write(str(zp_in))
                    with open(os.path.join(mdir, "NT.txt"), "w") as f:
                        f.write(str(NT))
                    print(f"LN1 real-data mems -> {mdir} (NT={NT}, zp_in={zp_in})",
                          flush=True)

                    # ---- layer-0 softmax real-data vectors (head 0) ----
                    sdir = os.path.join(outdir, "smx_real")
                    os.makedirs(sdir, exist_ok=True)
                    ac = cp["attn_code"][0, 0].to(torch.int64)       # [Mq,Mk] head0
                    pg = cp["probs"][0, 0].to(torch.int64)           # [Mq,Mk] probability codes
                    sf = float(blk.attn.qact_attn1.quantizer.scale)
                    czc = int(round(sf * 1.4426950408889634 * (1 << 32)))
                    Mk = ac.shape[1]; NR = ac.shape[0]
                    with open(os.path.join(sdir, "row.mem"), "w") as f:
                        for v in ac.cpu().numpy().ravel(): f.write(f"{int(v)&0xff:02x}\n")
                    with open(os.path.join(sdir, "exp.mem"), "w") as f:
                        for v in pg.cpu().numpy().ravel(): f.write(f"{int(v)&0xff:02x}\n")
                    with open(os.path.join(sdir, "cz.mem"), "w") as f:
                        for _ in range(NR): f.write(f"{czc & ((1<<64)-1):016x}\n")
                    with open(os.path.join(sdir, "NR.txt"), "w") as f:
                        f.write(f"{NR} {Mk}")
                    # raw QKt accumulators (head 0) + score requant constants:
                    # the sequencer requants acc->uint8 AT COLLECTION (feed TB)
                    acc0 = cp["attn_acc"][0, 0].to(torch.int64)      # [Mq,Mk]
                    rqM0, rqSH, rqZP = cp["attn_rq"]
                    with open(os.path.join(sdir, "acc.mem"), "w") as f:
                        for v in acc0.cpu().numpy().ravel():
                            f.write(f"{int(v) & 0xffffffff:08x}\n")
                    with open(os.path.join(sdir, "rq.txt"), "w") as f:
                        f.write(f"{rqM0} {rqSH} {rqZP}")
                    print(f"SMX real-data mems -> {sdir} (NR={NR} Mk={Mk} "
                          f"rq M0={rqM0} SH={rqSH} zp={rqZP} "
                          f"acc range [{acc0.min().item()},{acc0.max().item()}])",
                          flush=True)

                    # ---- layer-0 residual-1 real-data vectors (needs --int-res) ----
                    if "res1" in cp:
                        rr = cp["res1"]
                        rdir = os.path.join(outdir, "res_real")
                        os.makedirs(rdir, exist_ok=True)
                        def wm(fn, t, w):
                            with open(os.path.join(rdir, fn), "w") as f:
                                for v in np.asarray(t.cpu().numpy() if hasattr(t, "cpu") else t,
                                                    np.int64).ravel():
                                    f.write(f"{int(v) & ((1<<w)-1):0{(w+3)//4}x}\n")
                        wm("old_u8.mem", rr["old_u8"][0], 8)
                        wm("y_u8.mem",   rr["y_u8"][0], 8)
                        wm("new_u8.mem", rr["new_u8"][0], 8)
                        wm("ao.mem", rr["ao"], 2)
                        wm("an.mem", rr["an"], 2)
                        with open(os.path.join(rdir, "consts.txt"), "w") as f:
                            f.write(f"{rr['M0a']} {rr['M0b']} {rr['TS']} "
                                    f"{rr['zpo']} {rr['zpy']} {rr['zpn']}")
                        print(f"RES real-data mems -> {rdir} "
                              f"(M0a={rr['M0a']} M0b={rr['M0b']} TS={rr['TS']} "
                              f"zpo={rr['zpo']} zpy={rr['zpy']} zpn={rr['zpn']})",
                              flush=True)
            store["block0_input"] = cap["x"].to(torch.int32).cpu().numpy() \
                if cap["x"].dtype != torch.float32 else cap["x"].cpu().numpy()
            store["y_final"] = x.detach().to(torch.int32).cpu().numpy()
            if args.int_back:
                lq_in, lq_out = model.blocks[-1].qact4.quantizer, model.qact2.quantizer
                ihead = IntLinear(model.head, model.qact2, model.act_out)
                if GFOLD:                                    # gamma fold: final LN emits z, head folded
                    lnf, zqf = huang_ln_codes(x, lq_in, lq_out, model.norm.weight, model.norm.bias,
                                              fold_key=("lnf",))
                    fold_intlinear(ihead, model.head, model.norm.weight, model.norm.bias, zqf)
                    store["B_lnf_fold_s"], store["B_lnf_fold_zp"] = float(zqf.scale), int(zqf.zero_point)
                else:
                    lnf = huang_ln_codes(x, lq_in, lq_out, model.norm.weight, model.norm.bias)
                lg = ihead(lnf[:, :1, :])[0, 0]
                aB, bB = alpha_of(lq_in)
                store["B_lnf_alpha"], store["B_lnf_base"] = aB, bB
                store["B_lnf_gamma"] = model.norm.weight.detach().cpu().numpy()
                store["B_lnf_beta"] = model.norm.bias.detach().cpu().numpy()
                store["B_lnf_s_out"] = float(lq_out.scale)
                store["B_lnf_zp_out"] = int(lq_out.zero_point)
                store["B_lnf_gold"] = lnf[0].to(torch.int32).cpu().numpy()          # [197,768]
                store["B_head_Wcodes"] = ihead.Wt.t().to(torch.int8).cpu().numpy() # [1000,768]
                store["B_head_M0"] = ihead.M0.cpu().numpy(); store["B_head_SH"] = ihead.SH.cpu().numpy()
                store["B_head_bias_acc"] = ihead.bias_acc.cpu().numpy()
                store["B_head_zp_in"] = ihead.zp_x; store["B_head_zp_out"] = ihead.zp_y
                store["B_logits_u8"] = lg.to(torch.int32).cpu().numpy()             # [1000]
                print(f"S7 back exported: argmax {int(lg.argmax())} (label {val0[EXPORT_IDX][1]}, val index {EXPORT_IDX})",
                      flush=True)
        store["GFOLD"] = int(GFOLD)
        np.savez_compressed(os.path.join(outdir, "golden_v2.npz"), **store)
        # layer-0 entries of the export (keys without the L0_ prefix)
        L0 = {k[3:]: store[k] for k in store if k.startswith("L0_")}
        print(f"golden_v2 export: {len(store)} arrays -> "
              f"{outdir}/golden_v2.npz", flush=True)
        print("per-layer constants: qkv/proj/fc1/fc2 Wcodes+M0+SH+bias_acc+zp, "
              "LN PTF alpha/base/gamma/beta, attn+softmax scales", flush=True)
        print("per-stage img0 goldens: ln1,Q,K,V,probs,ctx,attn_out,ln2,"
              "h1g,fc2 (x12 layers) + block0_input + y_final", flush=True)
        print("h1 GELU-input scale is STATIC (calibrated per layer, deployable).",
              flush=True)
        return

    val_ds = CityNpy(os.path.join(CITY, args.city_split))
    if args.start:
        val_ds = torch.utils.data.Subset(val_ds, range(args.start, len(val_ds)))
        print(f"RESUME: val images [{args.start}, {args.start + len(val_ds)})", flush=True)
    val_ld = torch.utils.data.DataLoader(val_ds, batch_size=args.bs,
                                         shuffle=False, num_workers=8,
                                         pin_memory=True)
    n = hit = 0
    BOARD = {"pix": [], "x": [], "lg": [], "lab": []}
    PE_MODE = args.pe_mode
    IPE = IntPatchEmbed(model) if args.int_front else None
    IHEAD = IntLinear(model.head, model.qact2, model.act_out) if args.int_back else None
    if IHEAD is not None and ZSAT_ENC_ONLY:
        IHEAD.nozsat = True                               # classifier: deployed arithmetic
    def forward_logits(im):
        if args.int_front:
            with torch.no_grad():
                x = int_front(model, IPE, im)
        else:
            try:
                with torch.no_grad():
                    model(im)
            except _Stop:
                pass
            x = cap["x"]
        with torch.no_grad():
            for li, blk in enumerate(model.blocks):
                last_q = model.qact1.quantizer if li == 0 else \
                    model.blocks[li - 1].qact4.quantizer
                x = block_forward(blk, IL[li], x, last_q)
            #  x is the dequantized float on the last qact4 grid (ptf_residual_codes): recover the u8 codes the RTL holds
            _q4 = model.blocks[-1].qact4.quantizer
            _s4 = _q4.scale.detach().to(DEV).double().reshape(-1)
            BOARD["_x"] = (torch.round(x.double() / _s4) + int(_q4.zero_point)).clamp(0, 255)
            BOARD["_xf"] = x
            if args.int_back:
                #  final LN (same integer LN as LN1/LN2) on the CLS token, then
                #  the head as an engine GEMM -> act_out codes -> argmax
                xc = x[:, :1, :]
                if HUANG_LN and GFOLD:
                    hc, zqf = huang_ln_codes(xc, model.blocks[-1].qact4.quantizer,
                                             model.qact2.quantizer, model.norm.weight, model.norm.bias,
                                             fold_key=("lnf",))
                    if not getattr(IHEAD, "_folded", False):
                        fold_intlinear(IHEAD, model.head, model.norm.weight, model.norm.bias, zqf)
                elif HUANG_LN:
                    hc = huang_ln_codes(xc, model.blocks[-1].qact4.quantizer,
                                        model.qact2.quantizer, model.norm.weight, model.norm.bias)
                else:
                    hc = rtl_ln_codes(xc, model.blocks[-1].qact4.quantizer,
                                      model.qact2.quantizer, model.norm.weight, model.norm.bias)
                ACC_MAX["head"] = max(ACC_MAX["head"],
                                      int(mm_int(hc - 128, IHEAD.Wt).abs().max()))
                logits = IHEAD(hc)[:, 0, :]
            else:
                x = model.norm(x, model.blocks[-1].qact4.quantizer,
                               model.qact2.quantizer)[:, 0]
                x = model.qact2(x)
                logits = model.head(model.pre_logits(x))
        return logits

    if GFOLD:                                                # calibrate the folded LN scales on TRAIN images
        _cim = next(iter(torch.utils.data.DataLoader(CITY_TRAIN(),
                                                     batch_size=64, shuffle=True, num_workers=4)))[0].to(DEV)
        forward_logits(_cim)
        del _cim; torch.cuda.empty_cache()
        print(f"GFOLD calibrated {len(ZFOLD)} LN outputs (pct {GFOLD_PCT})", flush=True)
    t0 = time.time()
    W32 = M3F.load_weights(0)
    COS, REL, AGR, TOP1 = [], [], {i: 0 for i in ECOUNT}, {i: 0 for i in ECOUNT}
    ntok = 0
    for im, lab in val_ld:
        im = im.to(DEV)
        forward_logits(im)
        xq = BOARD["_xf"].double().cpu()
        for b in range(im.shape[0]):
            tr = []
            xf = M3F.forward(((im[b].double().cpu() * 0.5 + 0.5)).float(), W32, "all", "tanh", trace=tr).double()
            COS.append(float(torch.nn.functional.cosine_similarity(xq[b].flatten(), xf.flatten(), dim=0)))
            REL.append(float((xq[b] - xf).pow(2).mean() / xf.pow(2).mean()))
            for (li, fti, _, _) in tr:
                it = ROUTE[li][b].cpu()
                AGR[li] += int((torch.sort(it, -1).values == torch.sort(fti, -1).values).all(-1).sum())
                TOP1[li] += int((it[:, 0] == fti[:, 0]).sum())
        ntok += im.shape[0] * xq.shape[1]
        if args.board_out:
            BOARD["pix"].append(IPE.last_pix.to(torch.uint8).cpu().numpy())
            BOARD["x"].append(BOARD["_x"].to(torch.uint8).cpu().numpy())
            BOARD["lab"].append(lab.to(torch.int32).cpu().numpy())
        n += im.shape[0]
        if n % 100 < args.bs:
            el = time.time() - t0
            print(f"{n:5d} imgs  cos mean {np.mean(COS):.5f} min {np.min(COS):.5f}  rel-MSE mean {np.mean(REL):.2e}  "
                  f"({el:.0f}s)", flush=True)
        if args.limit and n >= args.limit:
            break
    print(f"\nM3VIT W8A8 vs float encoder on {n} {args.city_split} images: cosine mean {np.mean(COS):.5f} "
          f"median {np.median(COS):.5f} min {np.min(COS):.5f}; relative MSE mean {np.mean(REL):.3e} max {np.max(REL):.3e}", flush=True)
    for li in AGR:
        print(f"ROUTING L{li}: same top-2 set {100.0 * AGR[li] / ntok:.2f} %  same top-1 {100.0 * TOP1[li] / ntok:.2f} %  "
              f"tokens/expert (int, all images) {ECOUNT[li]}", flush=True)
    if args.board_out:
        np.savez(args.board_out, pix_u8=np.concatenate(BOARD["pix"]), x_u8=np.concatenate(BOARD["x"]),
                 index=np.concatenate(BOARD["lab"]))
        print(f"board goldens: {n} images -> {args.board_out}", flush=True)
    json.dump({"n": n, "split": args.city_split, "cos": COS, "rel_mse": REL,
               "route_set": {li: AGR[li] / ntok for li in AGR}, "route_top1": {li: TOP1[li] / ntok for li in TOP1},
               "tokens_per_expert": ECOUNT}, open(os.path.join(HERE, f"checks_{os.environ.get('RUN_TAG', 'x')}_{n}.json"), "w"), indent=1)
    return
    acc = 100.0 * hit / n
    if args.board_out:
        np.savez(args.board_out, pix_u8=np.concatenate(BOARD["pix"]), x_u8=np.concatenate(BOARD["x"]),
                 logits_u8=np.concatenate(BOARD["lg"]), label=np.concatenate(BOARD["lab"]))
        print(f"board goldens: {n} images -> {args.board_out}", flush=True)
    print(f"\nHITS {hit} of {n} (val images [{args.start}, {args.start + n}))", flush=True)
    print(f"\nFQVIT-FAITHFUL (engine-int GEMMs) top-1: {acc:.3f} on {n}"
          f"  [int_front={args.int_front} int_back={args.int_back}]", flush=True)
    print(f"S7 pe_mode={PE_MODE}  max|acc+bias| patch-embed {ACC_MAX['pe_ab']}", flush=True)
    print(f"S7 census max|partial sum|: patch-embed {ACC_MAX['pe']}  head {ACC_MAX['head']}"
          f"  (22-bit limit 2097151)", flush=True)
    st = N128["static"]
    tot = {k: sum(v[k] for v in st.values()) for k in ("n128", "trig", "a2_128", "elements")}
    print(f"\nNEG128 mode={NEG128}  static weight-side operands: -128 codes={tot['n128']}  "
          f"trigger pairs={tot['trig']}  A2=+128 pairs={tot['a2_128']}  of {tot['elements']} weights", flush=True)
    for cls in ("patch_embed", "qkv", "proj", "fc1", "fc2", "head"):
        sel = {k: v for k, v in st.items() if k == cls or k.endswith("_" + cls)}
        if sel:
            print(f"NEG128   {cls:12s} -128={sum(v['n128'] for v in sel.values()):6d}  "
                  f"trig={sum(v['trig'] for v in sel.values()):5d}  layers with trig="
                  f"{sum(1 for v in sel.values() if v['trig'])}/{len(sel)}", flush=True)
    for T in ("K", "V"):
        t = N128[T].sum(0)
        print(f"NEG128 runtime {T}: -128={int(t[0])}  trigger pairs={int(t[1])}  A2=+128 pairs={int(t[2])}  "
              f"over {N128[T + 'el']} elements, {n} images  (= {int(t[0])/max(n,1):.3f} -128/img, "
              f"{int(t[1])/max(n,1):.3f} triggers/img)", flush=True)
        print(f"NEG128   {T} per layer (-128 / trig): " + "  ".join(
            f"L{i}:{int(N128[T][i,0])}/{int(N128[T][i,1])}" for i in range(12)), flush=True)
    print("NEG128 K/V zero point per layer (zp_a; -128 needs code = zp_a-128 >= 0): " + "  ".join(
        f"L{i}:zp={N128['zp'].get(i)} kmin={N128['kmin'].get(i)} vmin={N128['vmin'].get(i)}" for i in range(12)), flush=True)
    json.dump({"mode": NEG128, "top1": acc, "zp": N128.get("zp"), "kmin": N128.get("kmin"), "vmin": N128.get("vmin"), "hits": hit, "n": n, "static": st, "static_total": tot,
               "K_per_layer": N128["K"].tolist(), "V_per_layer": N128["V"].tolist(),
               "K_elements": N128["Kel"], "V_elements": N128["Vel"]},
              open(os.path.join(HERE, f"checks_{os.environ.get('RUN_TAG', 'x')}_{n}.json"), "w"), indent=1)
    return
    json.dump({"top1": acc, "n": n, "data": args.data,
               "mode": "fqvit_faithful_engine_int",
               "attn": "8bit-uniform" if args.no_lis else "4bit-LIS",
               "strict_parts": sorted(SP)},
              open(os.path.join(HERE, "eval_fqvit_faithful_888.json" if args.no_lis else "eval_fqvit_faithful.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
