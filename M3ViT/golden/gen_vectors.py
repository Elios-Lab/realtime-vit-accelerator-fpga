#!/usr/bin/env python3
"""gen_vectors.py -- simulation vectors for M3ViT from m3_gf/golden_v2.npz (int_model.py --export).
Dense layers and FRONT as in the gen_vectors.py of the ViT designs, with 129 tokens. The GELU LUTs are taken from
the npz (the model's tanh GELU, same torch ops as int_model.py). No BACK stage (M3ViT encoder output = layer-11 x).
Per MoE layer in addition:
  L{li}/MOE/  gate_w.memh [16x192 int8], gate_b.memh [16 int32], gate_m0/sh, etab.memh [4096], consts.json
              (zp3, comb_M0, comb_SH, zp_o, zp_y), goldens ln2_gold [129x192], sc_gold [129x16 int12],
              ti_gold [129x2], w_gold [129x2 Q15], y_gold (combined u8) [129x192]
  L{li}/E{e}/ w1 (D x EH) + w1_m0/sh/bias, w2 (EH x D) + w2_m0/sh/bias, gelu_tab, and for the active experts
              rows.memh (token indices), in_gold (packed LN2 rows), h1g_gold, out_gold (packed outputs)
Every PS step and every expert FFN is REPLAYED here in numpy from the dumped integers (arithmetic of the array:
PMACV wrap, folded bias, M0/shift round, FC2 rq_wrap) and asserted equal to the tensors of int_model.py.
env SMX_PMAX (default 128) and PMACV_W (default 24): same switches as in int_model.py.
usage: python gen_vectors.py m3_gf/golden_v2.npz <out_dir>
"""
import json
import math
import os
import sys

import numpy as np

SMX_PMAX = int(os.environ.get("SMX_PMAX", "128"))
PMACV_W = int(os.environ.get("PMACV_W", "24"))
NPZ, OUT = sys.argv[1], sys.argv[2]
L, E = 12, 16
LOG2E = 1.4426950408889634
d = np.load(NPZ)
D = int(d['L0_qkv_Wcodes'].shape[1]); DA = int(d['L0_qkv_Wcodes'].shape[0]) // 3; DFF = int(d['L0_fc1_Wcodes'].shape[0])
NH = int(d['L0_golden_probs'].shape[1]); M = int(d['L0_golden_ln1'].shape[1])
EH = int(d['L1_e0_w1'].shape[0])
MOE = [li for li in range(L) if f"L{li}_moe" in d]
print(f"sizes from npz: D={D} DA={DA} DFF={DFF} EH={EH} heads={NH} tokens={M} MoE layers {MOE}")
assert M == 129 and "GFOLD" in d and int(d["GFOLD"]) == 1
os.makedirs(OUT, exist_ok=True)


def m0_shift(mult, mb=15):
    if mult <= 0:
        return 0, 5
    e = math.ceil(math.log2(mult)); frac = mult / 2.0**e
    while frac < 0.5: e -= 1; frac = mult / 2.0**e
    while frac >= 1.0: e += 1; frac = mult / 2.0**e
    m = round(frac * (1 << mb))
    if m >= (1 << mb): m = (1 << (mb - 1)); e += 1
    if -e < 5:                       # wl_requant shift range [5, 24] (= int_model.py m0_shift hw=True)
        m = int(round(m * 2.0 ** (-e - 5))); e = -5
    return int(m), int(-e)


def wr(path, arr, width):
    mask = (1 << width) - 1
    with open(path, "w") as f:
        for v in np.asarray(arr, np.int64).ravel():
            f.write(f"{int(v) & mask:0{(width + 3) // 4}x}\n")


def wrapP(a, w=PMACV_W):
    h = 1 << (w - 1)
    return ((a + h) % (1 << w)) - h


def fold_bias(W, bias_acc, zp_in):
    return np.asarray(bias_acc, np.int64) + (128 - int(zp_in)) * W.astype(np.int64).sum(axis=1)


def dump_gemm(ldir, name, W, M0, SH, bias_acc, zp_in):
    """W [out,in] codes; dump W.T [in,out] + folded prm constants."""
    wr(os.path.join(ldir, f"{name}.memh"), W.T, 8)
    wr(os.path.join(ldir, f"{name}_m0.memh"), M0, 16)
    wr(os.path.join(ldir, f"{name}_sh.memh"), SH, 6)
    wr(os.path.join(ldir, f"{name}_bias.memh"), fold_bias(W, bias_acc, zp_in), 32)


def engine_gemm(x_u8, W, M0, SH, bias_acc, zp_in, zp_out, rq_wrap=False):
    """the engine on u8 FM rows: PMACV-wrapped sum of (x-128) W, + folded bias (wide; FC2 wraps the sum),
    round M0/shift, + zp_out, clamp u8."""
    acc = wrapP((x_u8.astype(np.int64) - 128) @ W.astype(np.int64).T)
    ab = acc + fold_bias(W, bias_acc, zp_in)[None, :]
    if rq_wrap:
        ab = wrapP(ab)
    M0 = np.asarray(M0, np.int64)[None, :]; SH = np.asarray(SH, np.int64)[None, :]
    assert (14 + SH).min() >= 0
    code = ((ab * M0 + (np.int64(1) << (14 + SH))) >> (15 + SH)) + int(zp_out)
    return np.clip(code, 0, 255)


lcon = {k: [] for k in (
    "ln1_m0", "ln1_sh", "ln1_zp", "ln1_zpin",
    "ln2_m0", "ln2_sh", "ln2_zp", "ln2_zpin",
    "sx_m0", "sx_sh", "sx_zp", "cz_lo", "cz_hi",
    "ctx_m0", "ctx_sh", "ctx_zp",
    "zp_qkv_out", "zp_wo_out", "zp_fc2_out",
    "r1_m0a", "r1_m0b", "r1_ts", "r1_zpo", "r1_zpy", "r1_zpn",
    "r2_m0a", "r2_m0b", "r2_ts", "r2_zpo", "r2_zpy", "r2_zpn")}
CHK = {}
SH_RANGE = []                        # every engine requant shift must lie in [5, 24] (wl_requant)

for li in range(L):
    ldir = os.path.join(OUT, f"L{li:02d}")
    os.makedirs(ldir, exist_ok=True)
    P = lambda k: d[f"L{li}_{k}"]
    moe = li in MOE

    # ---- attention GEMMs ----
    Wqkv = P("qkv_Wcodes").astype(np.int64)
    M0q, SHq, Bq = P("qkv_M0"), P("qkv_SH"), P("qkv_bias_acc")
    zqi = int(P("qkv_zp_in"))
    for i, nm in enumerate(("wq", "wk", "wv")):
        sl = slice(i * DA, (i + 1) * DA)
        dump_gemm(ldir, nm, Wqkv[sl], M0q[sl], SHq[sl], Bq[sl], zqi)
    dump_gemm(ldir, "wo", P("proj_Wcodes").astype(np.int64), P("proj_M0"), P("proj_SH"), P("proj_bias_acc"),
              int(P("proj_zp_in")))
    ln2g = P("golden_ln2")[0].astype(np.int64)                      # [M, D] u8 = region A after LN2
    zp3 = int(P("fc1_zp_x"))
    assert zp3 == int(P("ln2_fold_zp"))

    if not moe:
        # ---- dense FFN (FC1 -> h1 codes zp 128, fused GELU LUT, FC2) + replay ----
        W1 = P("fc1_Wcodes").astype(np.int64)
        s_x1, s_w1 = float(P("fc1_s_x")), P("fc1_s_w").astype(np.float64)
        s_h1 = float(P("s_h1"))
        m0s = np.zeros(DFF, np.int64); shs = np.zeros(DFF, np.int64)
        for c in range(DFF):
            m0s[c], shs[c] = m0_shift(s_x1 * s_w1[c] / s_h1)
        b1acc = np.round(np.asarray(P("fc1_bias"), np.float64) / (s_x1 * s_w1)).astype(np.int64)
        dump_gemm(ldir, "w1", W1, m0s, shs, b1acc, zp3)
        W2 = P("fc2_Wcodes").astype(np.int64)
        dump_gemm(ldir, "w2", W2, P("fc2_M0"), P("fc2_SH"), P("fc2_bias_acc"), int(P("fc2_zp_in")))
        lut = P("gelu_lut").astype(np.int64)
        h1 = engine_gemm(ln2g, W1, m0s, shs, b1acc, zp3, 128)
        g = lut[h1]
        assert np.array_equal(g, P("golden_h1g")[0]), f"L{li} dense FC1+GELU replay != golden h1g"
        f2 = engine_gemm(g, W2, P("fc2_M0"), P("fc2_SH"), P("fc2_bias_acc"), int(P("fc2_zp_in")), int(P("fc2_zp_out")),
                         rq_wrap=True)
        assert np.array_equal(f2, P("golden_fc2")[0]), f"L{li} dense FC2 replay != golden fc2"
        zp_fc2_out = int(P("fc2_zp_out"))
        CHK[f"L{li}"] = "dense FFN replay bit-exact"
    else:
        # ---- MoE layer: PS gate / top-2 / weights / combine + 16 expert FFNs, all replayed ----
        md = os.path.join(ldir, "MOE"); os.makedirs(md, exist_ok=True)
        Wg = P("gate_W").astype(np.int64); gb = P("gate_b").astype(np.int64)
        gM0, gSH = P("gate_M0").astype(np.int64), P("gate_SH").astype(np.int64)
        etab = P("etab").astype(np.int64)
        cM0, cSH, zp_o, zp_y = int(P("comb_M0")), int(P("comb_SH")), int(P("zp_o")), int(P("zp_y"))
        assert int(P("zp3")) == zp3 and (14 + gSH).min() >= 0 and 14 + cSH >= 0 and etab.max() <= 65536
        accg = (ln2g - zp3) @ Wg.T + gb[None, :]
        assert np.abs(accg).max() < 2**31
        sc = np.clip((accg * gM0 + (np.int64(1) << (14 + gSH))) >> (15 + gSH), -2048, 2047)
        assert np.array_equal(sc, P("moe_sc")), f"L{li} gate score replay"
        key = sc * 16 + (E - 1 - np.arange(E))[None, :]
        ti = np.argsort(-key, axis=1, kind="stable")[:, :2]
        assert np.array_equal(ti, P("moe_ti")), f"L{li} top-2 replay"
        dlt = np.clip(sc.max(1, keepdims=True) - sc, 0, 4095)
        ev = etab[dlt]
        wq = (np.take_along_axis(ev, ti, 1) << 15) // ev.sum(1, keepdims=True)
        assert np.array_equal(wq, P("moe_w")), f"L{li} Q15 weight replay"
        acc_y = np.zeros((M, D), np.int64)
        act = []
        for e in range(E):
            ed = os.path.join(ldir, f"E{e:02d}"); os.makedirs(ed, exist_ok=True)
            W1e = P(f"e{e}_w1").astype(np.int64); W2e = P(f"e{e}_w2").astype(np.int64)
            assert W1e.shape == (EH, D) and W2e.shape == (D, EH)
            h1M0, h1SH, b1 = P(f"e{e}_h1M0"), P(f"e{e}_h1SH"), P(f"e{e}_b1")
            dump_gemm(ed, "w1", W1e, h1M0, h1SH, b1, zp3)
            dump_gemm(ed, "w2", W2e, P(f"e{e}_M0"), P(f"e{e}_SH"), P(f"e{e}_bias_acc"), int(P(f"e{e}_zp_in")))
            lut = P(f"e{e}_lut").astype(np.int64)
            wr(os.path.join(ed, "gelu_tab.memh"), lut, 8)
            rows = np.nonzero((ti == e).any(1))[0]
            if f"L{li}_e{e}_rows" in d:
                r_ = P(f"e{e}_rows")
                assert np.array_equal(np.sort(r_), rows) and np.array_equal(r_, rows), f"L{li} E{e} row order"
            if rows.size == 0:
                assert f"L{li}_e{e}_rows" not in d
                continue
            act.append(e)
            xin = ln2g[rows]
            h1 = engine_gemm(xin, W1e, h1M0, h1SH, b1, zp3, 128)
            g = lut[h1]
            assert np.array_equal(g, P(f"e{e}_gc")), f"L{li} E{e} FC1+GELU replay"
            oc = engine_gemm(g, W2e, P(f"e{e}_M0"), P(f"e{e}_SH"), P(f"e{e}_bias_acc"), int(P(f"e{e}_zp_in")), zp_o,
                             rq_wrap=True)
            assert np.array_equal(oc, P(f"e{e}_oc")), f"L{li} E{e} FC2 replay"
            slot = np.where(ti[rows, 0] == e, 0, 1)
            acc_y[rows] += wq[rows, slot][:, None] * (oc - zp_o)
            wr(os.path.join(ed, "rows.memh"), rows, 16)
            wr(os.path.join(ed, "in_gold.memh"), xin, 8)
            wr(os.path.join(ed, "h1g_gold.memh"), g, 8)
            wr(os.path.join(ed, "out_gold.memh"), oc, 8)
        yc = np.clip(((acc_y * cM0 + (np.int64(1) << (14 + cSH))) >> (15 + cSH)) + zp_y, 0, 255)
        assert np.array_equal(yc, P("moe_y").reshape(M, D)), f"L{li} combine replay"
        assert np.array_equal(yc, P("res2_y_u8")[0]), f"L{li} combined rows != RES2 addend"
        wr(os.path.join(md, "gate_w.memh"), Wg, 8)
        wr(os.path.join(md, "gate_b.memh"), gb, 32)
        wr(os.path.join(md, "gate_m0.memh"), gM0, 16)
        wr(os.path.join(md, "gate_sh.memh"), gSH, 6)
        wr(os.path.join(md, "etab.memh"), etab, 32)
        wr(os.path.join(md, "ln2_gold.memh"), ln2g, 8)
        wr(os.path.join(md, "sc_gold.memh"), sc, 16)
        wr(os.path.join(md, "ti_gold.memh"), ti, 8)
        wr(os.path.join(md, "w_gold.memh"), wq, 16)
        wr(os.path.join(md, "y_gold.memh"), yc, 8)
        json.dump({"zp3": zp3, "comb_M0": cM0, "comb_SH": cSH, "zp_o": zp_o, "zp_y": zp_y, "E": E, "EH": EH,
                   "active": act, "tokens": [int((ti == e).any(1).sum()) for e in range(E)]},
                  open(os.path.join(md, "consts.json"), "w"), indent=1)
        # dense-layer files the TB / image builder index per layer: GELU page unused (zeros)
        wr(os.path.join(ldir, "gelu_tab.memh"), np.zeros(256, np.int64), 8)
        zp_fc2_out = zp_o
        CHK[f"L{li}"] = f"MoE replay bit-exact: gate, top-2, Q15 weights, {len(act)} experts, combine"

    # ---- LN constants + alphas (gamma fold) ----
    for ln in ("ln1", "ln2"):
        g = np.round(P(f"{ln}_gamma").astype(np.float64) * 4096).astype(np.int64)
        b = np.round(P(f"{ln}_beta").astype(np.float64) * 4096).astype(np.int64)
        wr(os.path.join(ldir, f"{ln}_g.memh"), g, 18)
        wr(os.path.join(ldir, f"{ln}_b.memh"), b, 32)
        wr(os.path.join(ldir, f"{ln}_a.memh"), P(f"{ln}_ptf_alpha").astype(np.int64), 2)
    s_q1 = float(P("attn_s_qk"))
    m0, sh = m0_shift(1.0 / (65536.0 * float(P("ln1_fold_s"))))
    lcon["ln1_m0"].append(m0); lcon["ln1_sh"].append(sh)
    lcon["ln1_zp"].append(int(P("qkv_zp_in")))
    lcon["ln1_zpin"].append(int(P("res1_consts")[3]))
    m0, sh = m0_shift(1.0 / (65536.0 * float(P("ln2_fold_s"))))
    assert int(P("qkv_zp_in")) == int(P("ln1_fold_zp"))
    lcon["ln2_m0"].append(m0); lcon["ln2_sh"].append(sh)
    lcon["ln2_zp"].append(zp3)
    lcon["ln2_zpin"].append(int(P("res1_consts")[5]))
    # ---- attention constants ----
    s_prob = float(P("attn_prob_s"))
    m0, sh = m0_shift(s_q1 * s_q1 * float(P("attn_qk_scale")) / s_prob)
    lcon["sx_m0"].append(m0); lcon["sx_sh"].append(sh)
    lcon["sx_zp"].append(int(P("attn_prob_zp")))
    cz = int(round(s_prob * LOG2E * (1 << 32)))
    lcon["cz_lo"].append(cz & 0xFFFFFFFF); lcon["cz_hi"].append(cz >> 32)
    pmx = int(np.asarray(P("golden_probs")).max())
    assert pmx <= SMX_PMAX, f"L{li}: probs reach {pmx} > SMX_PMAX={SMX_PMAX}"
    m0, sh = m0_shift(s_q1 / (float(SMX_PMAX) * float(P("proj_s_x"))))
    lcon["ctx_m0"].append(m0); lcon["ctx_sh"].append(sh)
    lcon["ctx_zp"].append(int(P("proj_zp_in")))
    lcon["zp_qkv_out"].append(int(P("qkv_zp_out")))
    lcon["zp_wo_out"].append(int(P("proj_zp_out")))
    lcon["zp_fc2_out"].append(zp_fc2_out)
    for rk, pre in (("res1", "r1"), ("res2", "r2")):
        c6 = P(f"{rk}_consts")
        for j, nm in enumerate(("m0a", "m0b", "ts", "zpo", "zpy", "zpn")):
            lcon[f"{pre}_{nm}"].append(int(c6[j]))
        wr(os.path.join(ldir, f"{rk}_ao.memh"), P(f"{rk}_ao"), 2)
        wr(os.path.join(ldir, f"{rk}_an.memh"), P(f"{rk}_an"), 2)
    if moe:
        assert int(P("res2_consts")[4]) == zp_y, f"L{li}: RES2 zp_y != MoE combine zp_y"
    else:
        wr(os.path.join(ldir, "gelu_tab.memh"), P("gelu_lut").astype(np.int64), 8)
    # ---- goldens ----
    wr(os.path.join(ldir, "ln1_gold.memh"), P("golden_ln1")[0], 8)
    wr(os.path.join(ldir, "ln2_gold.memh"), ln2g, 8)
    wr(os.path.join(ldir, "y_gold.memh"), P("res2_new_u8")[0], 8)
    print(f"L{li:02d} done: {CHK[f'L{li}']}")

x0 = d["block0_input"][0].astype(np.float64)
sc0 = float(d["L0_ln1_ptf_base"]) * (2.0 ** d["L0_ln1_ptf_alpha"].astype(np.int64))
gx = np.clip(np.round(x0 / sc0), -256, 255) + int(d["L0_res1_consts"][3])
assert gx.min() >= 0 and gx.max() <= 255
wr(os.path.join(OUT, "g_x.memh"), gx.astype(np.int64), 8)
for k, w in (("ln1_m0", 16), ("ln1_sh", 6), ("ln1_zp", 16), ("ln1_zpin", 16),
             ("ln2_m0", 16), ("ln2_sh", 6), ("ln2_zp", 16), ("ln2_zpin", 16),
             ("sx_m0", 16), ("sx_sh", 6), ("sx_zp", 16), ("cz_lo", 32), ("cz_hi", 32),
             ("ctx_m0", 16), ("ctx_sh", 6), ("ctx_zp", 16),
             ("zp_qkv_out", 16), ("zp_wo_out", 16), ("zp_fc2_out", 16),
             ("r1_m0a", 18), ("r1_m0b", 18), ("r1_ts", 6), ("r1_zpo", 16), ("r1_zpy", 16), ("r1_zpn", 16),
             ("r2_m0a", 18), ("r2_m0b", 18), ("r2_ts", 6), ("r2_zpo", 16), ("r2_zpy", 16), ("r2_zpn", 16)):
    wr(os.path.join(OUT, f"lcon_{k}.memh"), np.asarray(lcon[k], np.int64), w)
json.dump({k: [int(v) for v in vv] for k, vv in lcon.items()}, open(os.path.join(OUT, "constants.json"), "w"), indent=1)

# ===== front: patch embedding + front residual (129 tokens, pixels 768 wide) =====
fd = os.path.join(OUT, "FRONT"); os.makedirs(fd, exist_ok=True)
pix = np.full((M, 768), 128, np.int64)
pix[1:] = d["F_pix_u8"]
wr(os.path.join(fd, "pix_u8.memh"), pix, 8)
dump_gemm(fd, "wpe", d["F_pe_Wcodes"].astype(np.int64), d["F_pe_M0"], d["F_pe_SH"], d["F_pe_bias_acc"], 128)
wr(os.path.join(fd, "embed_gold.memh"), d["F_embed_u8"], 8)
wr(os.path.join(fd, "pos_u8.memh"), d["F_pos_u8"], 8)
fc = [int(v) for v in d["F_res0_consts"]] + [int(d["F_pe_zp_out"])]
wr(os.path.join(fd, "front_consts.memh"), np.array(fc, np.int64), 18)
for nm in ("ao", "an"):
    a = np.asarray(d[f"F_res0_{nm}"])
    wr(os.path.join(fd, f"res0_{nm}.memh"), np.broadcast_to(a.reshape(-1), (D,)) if a.size == 1 else a, 2)
assert (d["F_res0_new_u8"][0] == gx).all() if d["F_res0_new_u8"].ndim == 3 else (d["F_res0_new_u8"] == gx).all(), \
    "front residual output != g_x"
# front replay: patch embedding on the engine
emb = engine_gemm(d["F_pix_u8"].astype(np.int64), d["F_pe_Wcodes"].astype(np.int64), d["F_pe_M0"], d["F_pe_SH"],
                  d["F_pe_bias_acc"], 128, int(d["F_pe_zp_out"]))
assert np.array_equal(emb, d["F_embed_u8"][1:]), "patch-embed replay"
# no BACK stage for M3ViT: the encoder output (layer-11 x) is the result; BACK/ holds only its expected value
bd = os.path.join(OUT, "BACK"); os.makedirs(bd, exist_ok=True)
wr(os.path.join(bd, "y_final_gold.memh"), d["L11_res2_new_u8"][0], 8)
json.dump(CHK, open(os.path.join(OUT, "REPLAY_CHECKS.json"), "w"), indent=1)
print(f"FRONT -> {fd} (patch-embed replay bit-exact); vector set {OUT}: {len(MOE)} MoE layers, all replays bit-exact")
