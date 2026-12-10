#!/usr/bin/env python3
"""gen_vectors.py -- simulation vectors of the 12 encoder layers, the front and the back from an int_model.py export.

usage: python3 gen_vectors.py <golden_v2.npz> <out_dir>
  Writes per layer (L00..L11) the weights with their requantizer constants, the LN constants, the GELU table
  and the expected outputs; in <out_dir> the layer-0 input g_x.memh, the per-layer constant lists
  lcon_*.memh and constants.json; FRONT/ (patch embedding + front residual) and BACK/ (final LN +
  classifier) when the npz carries them.
  The sizes (D, DA, DFF, heads, tokens) are taken from the npz.

Conventions:
  * buffers store u8 codes; the array recentres the feature map by 128 (MSB flip);
    the (128 - zp_in)*colsum(W) residue folds into the prm bias HERE.
  * weights dumped TRANSPOSED [K,N] row-major (index k*N+n).
  * FC1 pass: zp_out=128 (h1 offset-binary u8); GELU LUT indexed by u8.
  * LN beta has NO half-LSB offset.
The npz has to come from an --sv-exact export (all stages integer, see run_export.sh).
"""
import json
import math
import os
import sys

import numpy as np
#  env SMX_PMAX: softmax output scale of the export. The SV requant constant
#  ctx_m0/ctx_sh depends on it, so it has to equal the SMX_PMAX of the
#  int_model.py export (default 128, the scale of the run scripts).
SMX_PMAX = int(os.environ.get("SMX_PMAX", "128"))
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# python3 gen_vectors.py <golden_v2.npz> <out_dir>
#   writes the 12-layer set PLUS FRONT/ (patch embedding + front
#   residual) and BACK/ (final LN + classifier) when the npz carries them.
NPZ = sys.argv[1]
OUT = sys.argv[2]
L = 12
LOG2E = 1.4426950408889634

d = np.load(NPZ)
D = int(d['L0_qkv_Wcodes'].shape[1]); DA = int(d['L0_qkv_Wcodes'].shape[0]) // 3; DFF = int(d['L0_fc1_Wcodes'].shape[0])
NH = int(d['L0_golden_probs'].shape[1]); M = int(d['L0_golden_ln1'].shape[1])
print(f'sizes from npz: D={D} DA={DA} DFF={DFF} heads={NH} tokens={M}')
os.makedirs(OUT, exist_ok=True)
#  LN gamma fold (int_model.py --export with GFOLD=1): every LN emits z = xn/2^16 on its
#  own uint8 scale, v = ((xn*m0 + rnd) >> (15+sh)) + zp with (m0, sh) = m0_shift(1/(65536*s_z)); gamma/beta
#  live in the folded QKV / FC1 / head weights+bias (already in the npz). The ln*_g/_b files are still
#  written (the RTL ignores them under LN_GFOLD). An npz without the GFOLD key gives the gamma-path constants.
GF = "GFOLD" in d and int(d["GFOLD"]) == 1
print(f"GFOLD vector set: {GF}")


def m0_shift(mult, mb=15):
    if mult <= 0:
        return 0, 5
    e = math.ceil(math.log2(mult)); frac = mult / 2.0**e
    while frac < 0.5: e -= 1; frac = mult / 2.0**e
    while frac >= 1.0: e += 1; frac = mult / 2.0**e
    m = round(frac * (1 << mb))
    if m >= (1 << mb): m = (1 << (mb - 1)); e += 1
    return int(m), int(-e)


def wr(path, arr, width):
    mask = (1 << width) - 1
    with open(path, "w") as f:
        for v in np.asarray(arr, np.int64).ravel():
            f.write(f"{int(v) & mask:0{(width + 3) // 4}x}\n")


def dump_gemm(ldir, name, W, M0, SH, bias_acc, zp_in):
    """W [out,in] codes; dump W.T [in,out] + folded prm constants."""
    wr(os.path.join(ldir, f"{name}.memh"), W.T, 8)
    wr(os.path.join(ldir, f"{name}_m0.memh"), M0, 16)
    wr(os.path.join(ldir, f"{name}_sh.memh"), SH, 6)
    fold = np.asarray(bias_acc, np.int64) + \
        (128 - int(zp_in)) * W.astype(np.int64).sum(axis=1)
    wr(os.path.join(ldir, f"{name}_bias.memh"), fold, 32)


lcon = {k: [] for k in (
    "ln1_m0", "ln1_sh", "ln1_zp", "ln1_zpin",
    "ln2_m0", "ln2_sh", "ln2_zp", "ln2_zpin",
    "sx_m0", "sx_sh", "sx_zp", "cz_lo", "cz_hi",
    "ctx_m0", "ctx_sh", "ctx_zp",
    "zp_qkv_out", "zp_wo_out", "zp_fc2_out",
    "r1_m0a", "r1_m0b", "r1_ts", "r1_zpo", "r1_zpy", "r1_zpn",
    "r2_m0a", "r2_m0b", "r2_ts", "r2_zpo", "r2_zpy", "r2_zpn")}

for li in range(L):
    ldir = os.path.join(OUT, f"L{li:02d}")
    os.makedirs(ldir, exist_ok=True)
    P = lambda k: d[f"L{li}_{k}"]

    # ---- GEMMs ----
    Wqkv = P("qkv_Wcodes").astype(np.int64)        # [2304,768]
    M0q, SHq, Bq = P("qkv_M0"), P("qkv_SH"), P("qkv_bias_acc")
    zqi = int(P("qkv_zp_in"))
    for i, nm in enumerate(("wq", "wk", "wv")):
        sl = slice(i * DA, (i + 1) * DA)
        dump_gemm(ldir, nm, Wqkv[sl], M0q[sl], SHq[sl], Bq[sl], zqi)
    dump_gemm(ldir, "wo", P("proj_Wcodes").astype(np.int64),
              P("proj_M0"), P("proj_SH"), P("proj_bias_acc"),
              int(P("proj_zp_in")))
    # FC1 -> h1 codes (zp_out=128): M0/SH from s_x*s_w/s_h1
    W1 = P("fc1_Wcodes").astype(np.int64)
    s_x1, s_w1 = float(P("fc1_s_x")), P("fc1_s_w").astype(np.float64)
    s_h1 = float(P("s_h1"))
    m0s = np.zeros(DFF, np.int64); shs = np.zeros(DFF, np.int64)
    for c in range(DFF):
        m0s[c], shs[c] = m0_shift(s_x1 * s_w1[c] / s_h1)
    b1 = np.asarray(P("fc1_bias"), np.float64)
    b1acc = np.round(b1 / (s_x1 * s_w1)).astype(np.int64)
    dump_gemm(ldir, "w1", W1, m0s, shs, b1acc, int(P("fc1_zp_x")))
    dump_gemm(ldir, "w2", P("fc2_Wcodes").astype(np.int64),
              P("fc2_M0"), P("fc2_SH"), P("fc2_bias_acc"),
              int(P("fc2_zp_in")))

    # ---- LN constants (Q12, no half-LSB offset) + alphas ----
    for ln, (scl_key, zp_key) in (("ln1", ("qkv", "qkv")),
                                  ("ln2", ("fc1", "fc1"))):
        g = np.round(P(f"{ln}_gamma").astype(np.float64) * 4096).astype(np.int64)
        b = np.round(P(f"{ln}_beta").astype(np.float64) * 4096).astype(np.int64)
        wr(os.path.join(ldir, f"{ln}_g.memh"), g, 18)   # Q12 gamma, 18-bit field
        wr(os.path.join(ldir, f"{ln}_b.memh"), b, 32)
        a = P(f"{ln}_ptf_alpha").astype(np.int64)
        wr(os.path.join(ldir, f"{ln}_a.memh"), a, 2)
    s_q1 = float(P("attn_s_qk"))                   # attn.qact1 (QKV out, s_a)
    s_ln1o = float(P("qkv_s_x"))                   # blk.qact1 = LN1 OUT scale
    m0, sh = m0_shift(1.0 / (65536.0 * float(P("ln1_fold_s")))) if GF else \
        m0_shift(1.0 / (4096.0 * s_ln1o))          # the LN1 output scale, not attn_s_qk
    lcon["ln1_m0"].append(m0); lcon["ln1_sh"].append(sh)
    lcon["ln1_zp"].append(int(P("qkv_zp_in")))     # LN1 out zp = qkv in zp
    lcon["ln1_zpin"].append(int(P("res1_consts")[3]))   # zpo of res1 = x zp
    m0, sh = m0_shift(1.0 / (65536.0 * float(P("ln2_fold_s")))) if GF else \
        m0_shift(1.0 / (4096.0 * s_x1))
    if GF:
        assert int(P("qkv_zp_in")) == int(P("ln1_fold_zp")) and int(P("fc1_zp_x")) == int(P("ln2_fold_zp"))
    lcon["ln2_m0"].append(m0); lcon["ln2_sh"].append(sh)
    lcon["ln2_zp"].append(int(P("fc1_zp_x")))
    lcon["ln2_zpin"].append(int(P("res1_consts")[5]))   # zpn of res1

    # ---- attention constants ----
    s_prob = float(P("attn_prob_s"))
    mult = s_q1 * s_q1 * float(P("attn_qk_scale")) / s_prob
    m0, sh = m0_shift(mult)
    lcon["sx_m0"].append(m0); lcon["sx_sh"].append(sh)
    lcon["sx_zp"].append(int(P("attn_prob_zp")))
    cz = int(round(s_prob * LOG2E * (1 << 32)))
    lcon["cz_lo"].append(cz & 0xFFFFFFFF); lcon["cz_hi"].append(cz >> 32)
    s_ctx = float(P("proj_s_x"))
    pmx = int(np.asarray(P("golden_probs")).max())
    assert pmx <= SMX_PMAX, f"L{li}: probs reach {pmx} > SMX_PMAX={SMX_PMAX} (wrong scale?)"
    m0, sh = m0_shift(s_q1 / (float(SMX_PMAX) * s_ctx))   # probs on the SMX_PMAX scale
    lcon["ctx_m0"].append(m0); lcon["ctx_sh"].append(sh)
    lcon["ctx_zp"].append(int(P("proj_zp_in")))
    lcon["zp_qkv_out"].append(int(P("qkv_zp_out")))
    lcon["zp_wo_out"].append(int(P("proj_zp_out")))
    lcon["zp_fc2_out"].append(int(P("fc2_zp_out")))

    # ---- residual constants ----
    for rk, pre in (("res1", "r1"), ("res2", "r2")):
        c6 = P(f"{rk}_consts")
        for j, nm in enumerate(("m0a", "m0b", "ts", "zpo", "zpy", "zpn")):
            lcon[f"{pre}_{nm}"].append(int(c6[j]))
        wr(os.path.join(ldir, f"{rk}_ao.memh"), P(f"{rk}_ao"), 2)
        wr(os.path.join(ldir, f"{rk}_an.memh"), P(f"{rk}_an"), 2)

    # ---- GELU LUT over u8 h1 index ----
    idx = np.arange(256)
    h1 = (idx - 128).astype(np.float64) * s_h1
    gv = torch.nn.functional.gelu(torch.tensor(h1)).numpy()
    gz, gs = int(P("gout_zp")), float(P("gout_s"))
    lut = np.clip(np.round(gv / gs) + gz, 0, 255).astype(np.int64)
    wr(os.path.join(ldir, "gelu_tab.memh"), lut, 8)

    # ---- goldens (u8) ----
    wr(os.path.join(ldir, "ln1_gold.memh"), P("golden_ln1")[0], 8)
    wr(os.path.join(ldir, "y_gold.memh"), P("res2_new_u8")[0], 8)
    if li == 0:
        # layer-0 expected outputs per stage (to localize a divergence)
        pr = P("golden_probs")[0]            # [heads,197,197] ints, SMX_PMAX scale
        wr(os.path.join(ldir, f"probs_h{NH-2}.memh"), pr[NH-2], 8)   # last two heads (per-stage checks only)
        wr(os.path.join(ldir, f"probs_h{NH-1}.memh"), pr[NH-1], 8)
        wr(os.path.join(ldir, "ctx_gold.memh"), P("golden_ctx")[0], 8)
        wr(os.path.join(ldir, "ao_gold.memh"), P("golden_attn_out")[0], 8)
        wr(os.path.join(ldir, "res1_gold.memh"), P("res1_new_u8")[0], 8)
        wr(os.path.join(ldir, "ln2_gold.memh"), P("golden_ln2")[0], 8)
        wr(os.path.join(ldir, "h1g_gold.memh"), P("golden_h1g")[0], 8)
        wr(os.path.join(ldir, "fc2_gold.memh"), P("golden_fc2")[0], 8)
    print(f"L{li:02d} done")

# ---- shared ----
# layer-0 input u8 codes: round(x/sc_c) (9b clamp) + zp_in
x0 = d["block0_input"][0].astype(np.float64)
a0 = d["L0_ln1_ptf_alpha"].astype(np.int64)
b0 = float(d["L0_ln1_ptf_base"])
sc0 = b0 * (2.0 ** a0)
zp0 = int(d["L0_res1_consts"][3])
gx = np.clip(np.round(x0 / sc0), -256, 255) + zp0
assert gx.min() >= 0 and gx.max() <= 255
wr(os.path.join(OUT, "g_x.memh"), gx.astype(np.int64), 8)

for k, w in (("ln1_m0", 16), ("ln1_sh", 6), ("ln1_zp", 16), ("ln1_zpin", 16),
             ("ln2_m0", 16), ("ln2_sh", 6), ("ln2_zp", 16), ("ln2_zpin", 16),
             ("sx_m0", 16), ("sx_sh", 6), ("sx_zp", 16),
             ("cz_lo", 32), ("cz_hi", 32),
             ("ctx_m0", 16), ("ctx_sh", 6), ("ctx_zp", 16),
             ("zp_qkv_out", 16), ("zp_wo_out", 16), ("zp_fc2_out", 16),
             ("r1_m0a", 18), ("r1_m0b", 18), ("r1_ts", 6),
             ("r1_zpo", 16), ("r1_zpy", 16), ("r1_zpn", 16),
             ("r2_m0a", 18), ("r2_m0b", 18), ("r2_ts", 6),
             ("r2_zpo", 16), ("r2_zpy", 16), ("r2_zpn", 16)):
    wr(os.path.join(OUT, f"lcon_{k}.memh"), np.asarray(lcon[k], np.int64), w)
json.dump({k: [int(v) for v in vv] for k, vv in lcon.items()},
          open(os.path.join(OUT, "constants.json"), "w"), indent=1)
print(f"exported 12-layer C vectors to {OUT}")

# ===== front: patch embedding (GEMM) + front residual (embed + pos) =====
if "F_pix_u8" in d:
    fd = os.path.join(OUT, "FRONT"); os.makedirs(fd, exist_ok=True)
    pix = np.full((197, 768), 128, np.int64)            # row 0: dummy (u8 128 = 0); 768 = 16x16x3 pixels (NOT D)
    pix[1:] = d["F_pix_u8"]
    wr(os.path.join(fd, "pix_u8.memh"), pix, 8)          # -> FM region A
    dump_gemm(fd, "wpe", d["F_pe_Wcodes"].astype(np.int64), d["F_pe_M0"],
              d["F_pe_SH"], d["F_pe_bias_acc"], 128)   # u-128 is the FM: fold 0
    wr(os.path.join(fd, "embed_gold.memh"), d["F_embed_u8"], 8)   # B rows (row0 = CLS)
    wr(os.path.join(fd, "pos_u8.memh"), d["F_pos_u8"], 8)         # -> residual x
    c6 = d["F_res0_consts"]
    fc = [int(v) for v in c6] + [int(d["F_pe_zp_out"])]
    wr(os.path.join(fd, "front_consts.memh"), np.array(fc, np.int64), 18)
    #  qact_pos is PER-TENSOR: its PTF alpha is one value -> broadcast to the
    #  D lanes that the testbench indexes
    ao0 = np.broadcast_to(np.asarray(d["F_res0_ao"]).reshape(-1), (D,)) \
        if np.asarray(d["F_res0_ao"]).size == 1 else d["F_res0_ao"]
    an0 = np.broadcast_to(np.asarray(d["F_res0_an"]).reshape(-1), (D,)) \
        if np.asarray(d["F_res0_an"]).size == 1 else d["F_res0_an"]
    wr(os.path.join(fd, "res0_ao.memh"), ao0, 2)
    wr(os.path.join(fd, "res0_an.memh"), an0, 2)
    assert (d["F_res0_new_u8"] == np.loadtxt(os.path.join(OUT, "g_x.memh"),
            converters={0: lambda v: int(v, 16)}, dtype=np.int64).reshape(197, D)).all(), \
        "front residual output != g_x"
    print(f"FRONT -> {fd}  (M0a M0b TS zpo zpy zpn zp_pe = {fc})")

# ===== back: final LayerNorm + classifier =====
if "B_logits_u8" in d:
    bd = os.path.join(OUT, "BACK"); os.makedirs(bd, exist_ok=True)
    g = np.round(d["B_lnf_gamma"].astype(np.float64) * 4096).astype(np.int64)
    b = np.round(d["B_lnf_beta"].astype(np.float64) * 4096).astype(np.int64)
    wr(os.path.join(bd, "lnf_g.memh"), g, 18)
    wr(os.path.join(bd, "lnf_b.memh"), b, 32)
    wr(os.path.join(bd, "lnf_a.memh"), d["B_lnf_alpha"].astype(np.int64), 2)
    if GF:
        m0, sh = m0_shift(1.0 / (65536.0 * float(d["B_lnf_fold_s"])))
        zpo = int(d["B_lnf_fold_zp"])
        assert zpo == int(d["B_head_zp_in"])
    else:
        m0, sh = m0_shift(1.0 / (4096.0 * float(d["B_lnf_s_out"])))
        zpo = int(d["B_lnf_zp_out"])
    zpin = int(d[f"L{L-1}_res2_consts"][5])               # zpn of the last residual
    bc = [m0, sh, zpo, zpin, int(d["B_head_zp_out"])]
    wr(os.path.join(bd, "back_consts.memh"), np.array(bc, np.int64), 16)
    wr(os.path.join(bd, "lnf_gold.memh"), d["B_lnf_gold"], 8)
    dump_gemm(bd, "whead", d["B_head_Wcodes"].astype(np.int64), d["B_head_M0"],
              d["B_head_SH"], d["B_head_bias_acc"], int(d["B_head_zp_in"]))
    wr(os.path.join(bd, "logits_gold.memh"), d["B_logits_u8"], 8)
    print(f"BACK -> {bd}  (m0 sh zp zpin zp_head = {bc}), argmax "
          f"{int(np.argmax(d['B_logits_u8']))}")
