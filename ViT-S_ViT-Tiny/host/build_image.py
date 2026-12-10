#!/usr/bin/env python3
"""build_image.py -- one memory (DDR) image for the ViT-S / ViT-Tiny accelerator
system (wl_top_axi around wl_system, C=2 / R=4 / BP=16).

The sizes are read from the vector set (D, DA, DFF, PE_K). With PE_K > D the
front layout is: pixels -> region B with PE_K/32 subs/token, CLS row -> region A.

The image holds every blob, header beat, lcon CSR word and weight row that
the board program (main.c) and the system testbench (sim/tb_system.v) send
to the accelerator. All of it comes from one vector set (env VEC, written
by golden/gen_vectors.py, with its FRONT and BACK sets). Each item the host
streams is one section = one DMA transfer.
env: VEC (vector folder) and OUT (output folder) are required, IMG = file name,
WL_C (default 2).

WEIGHT STREAM (two row-interleaved AXIS streams, row i -> stream i%2, two
128-bit beats per 32-byte row, low half first). Engine consumption order
(wl_sequencer next_stage + heads):
    [PE: wpe PE_K x D]                              (front mode only)
    per layer: wk, wv, wq (D x DA)                  = segment A
               QKt(h) SV(h) for every head h        <- NOT in the image:
                   the PS builds them at runtime from the captured K/V
                   planes (gen_run in main.c, same row format as gen_rows
                   below)
               wo (DA x D), w1 (D x DFF), w2 (DFF x D) = segment B
    [HEAD: whead D x NCLS]                          (back mode only)
Every GEMM contributes a multiple of R*BP*C = 128 rows, so each segment
starts at even global row parity and its own even/odd split is exact.
Row format (the LOOP / anti-diagonal array, as gen_run in sim/tb_system.v):
    idx -> g2 = idx/(R*BP*C), rem = idx%(R*BP*C), st2 = rem/(C*BP),
           c2 = (rem%(C*BP))/BP, r2 = rem%BP
    lane i2: kk = (g2%np)*RBP + st2*BP + i2, nn = (r2 - i2) mod BP,
             n0 = ((g2/np)*C + c2)*2*BP + 2*nn,
             byte 2*i2 = W[kk][n0], byte 2*i2+1 = W[kk][n0+1] (0 outside)

CONTROL STREAM (s_cc) header beat, low 64 bits:
    {0xC0DE[63:48], type[47:44], stage[43:40], target_layer[39:36], len[31:0]}
    len = payload words of 8 B (2 per 128-bit beat)
    type 0 prm   (stage 1 wq, 2 wk, 3 wv, 7 wo, 10 w1, 12 w2; 14 patch-embed,
                  15 head)  8 B/channel {bias[63:32], 10'0, sh[21:16], m0[15:0]},
                  padded with zeros to nslice*32 channels
    type 1 ln1 / 2 ln2 / 7 final LN   8 B/channel {beta[63:32], 14'0, gamma18}
    type 3 gelu LUTs  12 x 256 B layer-major (once)
    type 5 rows       stage nibble = destination: 0 residual x, 1 region A,
                      2 region B (PE_K > D: patch pixels -> B, CLS row, one
                      token -> A); len = ntok*(row bytes/32)*4; payload
                      token-major 32 B rows
    type 6 alpha      1 B/channel {2'0, an, ao, ln2, ln1}, an = next layer's
                      ln1 alpha (= this layer's res2_an), ao ignored
LCON (CSR 0x0C) word: {v[17:0] << 14 | page[3:0] << 5 | slot[4:0]}
    pages 0..11 slots 0..29 (cz: slot 11 = cz[15:0], slot 12 = cz[32:16]);
    page 12 FRONT: slots 18..23 = front_consts[0..5], 17 = front_consts[6];
    page 13 BACK:  slots 0,1,4,5 = back_consts[0..3], 17 = back_consts[4]
MODE (CSR 0x1C) = {run_back[1], run_front[0]} -> 3 for the full pipeline.

IMAGE DIRECTORY (little-endian u32, every section 64-B aligned):
    0x00 magic 0x32454C57 ('WLE2')  0x04 version 1  0x08 nsec  0x0C total
    0x10 nsec x {id, layer, stage, offset, bytes, aux0, aux1, aux2}
    id 1 W0 / 2 W1 : stage 14 = PE rows, 0 = segment A, 1 = segment B,
                     15 = HEAD rows; layer = li (0 for PE/HEAD);
                     aux0 = rows in this half, aux1 = rows in the segment
    id 3 PRM (layer, stage)   id 4 LN (layer, type 1/2/7)   id 5 ALPHA (layer)
    id 6 GELU   id 7 ROWS (stage 0 = pos, 1 = pixels, 2 = CLS row; layer 0 =
                front set, 1 = g_x)
    id 8 LCON (aux0 = words)   id 9 YGOLD (L11 x)   id 10 LOGITS gold
"""
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VEC = os.environ["VEC"]
OUT = os.environ["OUT"]
os.makedirs(OUT, exist_ok=True)

def _n(path):
    return sum(1 for l in open(path) if l.strip())
M, L, NCLS = 197, 12, 1000
D = _n(os.path.join(VEC, "BACK", "lnf_g.memh"))                 # sizes from the vectors
DA = _n(os.path.join(VEC, "L00", "wq_m0.memh"))
DFF = _n(os.path.join(VEC, "L00", "w1_m0.memh"))
PE_K = _n(os.path.join(VEC, "FRONT", "wpe.memh")) // D
assert _n(os.path.join(VEC, "FRONT", "wpe.memh")) == PE_K * D and PE_K % 32 == 0
PIX_DST, CLS_DST = (2, 1) if PE_K > D else (1, 2)
print(f"sizes from {VEC}: D={D} DA={DA} DFF={DFF} PE_K={PE_K} pixels->{'B' if PIX_DST == 2 else 'A'}")
BP, R, C = 16, 4, int(os.environ.get("WL_C", "2"))
RBP, NBLK = R * BP, 2 * BP * C
DW = D // 32
SEG_A = (("wk", D, DA), ("wv", D, DA), ("wq", D, DA))
SEG_B = (("wo", DA, D), ("w1", D, DFF), ("w2", DFF, D))
PRM_STAGES = (("wq", 1, DA), ("wk", 2, DA), ("wv", 3, DA), ("wo", 7, D), ("w1", 10, DFF), ("w2", 12, D))
(SEC_W0, SEC_W1, SEC_PRM, SEC_LN, SEC_ALPHA, SEC_GELU, SEC_ROWS, SEC_LCON,
 SEC_YGOLD, SEC_LOGITS) = range(1, 11)
CC_PRM, CC_LN1, CC_LN2, CC_GELU, CC_ROWS, CC_ALPHA, CC_LNF = 0, 1, 2, 3, 5, 6, 7
MAGIC = 0x32454C57


def rd_memh(path, bits, signed=True):
    mask = (1 << bits) - 1
    v = np.array([int(l, 16) for l in open(path) if l.strip()], np.int64) & mask
    if signed:
        v = np.where(v >= (1 << (bits - 1)), v - (1 << bits), v)
    return v


def gen_rows(W, K, N):
    """Weight rows in engine consumption order (anti-diagonal LOOP array), int8
    pairs, as gen_run in sim/tb_system.v. Returns (rows[nrows, 32] int8, npass, nblocks)."""
    npass, nblocks = (K + RBP - 1) // RBP, (N + NBLK - 1) // NBLK
    nrows = npass * nblocks * R * BP * C
    idx = np.arange(nrows)
    g2, rem = idx // (R * BP * C), idx % (R * BP * C)
    st2, c2, r2 = rem // (C * BP), (rem % (C * BP)) // BP, rem % BP
    out = np.zeros((nrows, 2 * BP), np.int8)
    Wp = np.zeros((K + 1, N + 2), np.int8)           # zero guard row/cols
    Wp[:K, :N] = W
    for i2 in range(BP):
        kk = (g2 % npass) * RBP + st2 * BP + i2
        nn = (r2 - i2 + 4 * BP) % BP
        n0 = ((g2 // npass) * C + c2) * 2 * BP + 2 * nn
        kk_c = np.minimum(kk, K)                       # -> guard row (zeros)
        n0_c = np.minimum(n0, N)                       # -> guard cols (zeros)
        out[:, 2 * i2] = Wp[kk_c, n0_c]
        out[:, 2 * i2 + 1] = Wp[kk_c, np.minimum(n0 + 1, N + 1)]
    assert nrows % 2 == 0
    return out, npass, nblocks


def cc_header(typ, stage, tgt, words):
    lo = (0xC0DE << 48) | (typ << 44) | ((stage & 0xF) << 40) | ((tgt & 0xF) << 36) | (words & 0xFFFFFFFF)
    return struct.pack("<QQ", lo, 0)


def align64(b):
    return bytes(b) + b"\0" * (-len(b) % 64)


blob = bytearray()
dirs = []
man = {"format": "WLE2 engine_e ViT-B system image", "C": C, "vectors": os.path.abspath(VEC), "sections": []}


def put(sid, data, layer=0, stage=0, aux0=0, aux1=0, aux2=0, name=""):
    off = len(blob)
    blob.extend(align64(data))
    dirs.append((sid, layer, stage, off, len(data), aux0, aux1, aux2))
    man["sections"].append({"name": name, "id": sid, "layer": layer, "stage": stage,
                            "offset": off, "bytes": len(data), "aux0": aux0, "aux1": aux1})
    return off


def put_weights(rows, layer, stage, name):
    w0, w1 = rows[0::2], rows[1::2]
    put(SEC_W0, w0.tobytes(), layer, stage, aux0=w0.shape[0], aux1=rows.shape[0], name=name + "_w0")
    put(SEC_W1, w1.tobytes(), layer, stage, aux0=w1.shape[0], aux1=rows.shape[0], name=name + "_w1")


def gemm_rows(path, K, N):
    W = rd_memh(path, 8).astype(np.int8).reshape(K, N)
    rows, npass, nblocks = gen_rows(W, K, N)
    man.setdefault("gemms", []).append({"file": os.path.relpath(path, VEC), "npass": npass,
                                        "nblocks": nblocks, "rows": int(rows.shape[0])})
    return rows


# ---- weight streams: PE, per-layer segments A/B, HEAD -----------------------
put_weights(gemm_rows(os.path.join(VEC, "FRONT", "wpe.memh"), PE_K, D), 0, 14, "PE_wpe")
for li in range(L):
    ldir = os.path.join(VEC, f"L{li:02d}")
    ra = np.concatenate([gemm_rows(os.path.join(ldir, n + ".memh"), K, N) for n, K, N in SEG_A])
    put_weights(ra, li, 0, f"L{li:02d}_segA_kvq")
    rb = np.concatenate([gemm_rows(os.path.join(ldir, n + ".memh"), K, N) for n, K, N in SEG_B])
    put_weights(rb, li, 1, f"L{li:02d}_segB_wo_w1_w2")
put_weights(gemm_rows(os.path.join(VEC, "BACK", "whead.memh"), D, NCLS), 0, 15, "HEAD_whead")

# ---- prm blobs --------------------------------------------------------------
def prm_blob(prefix, stage, tgt, nch, nslice):
    m0 = rd_memh(prefix + "_m0.memh", 16, signed=False)
    sh = rd_memh(prefix + "_sh.memh", 6, signed=False)
    bs = rd_memh(prefix + "_bias.memh", 32, signed=False)
    assert len(m0) >= nch and len(sh) >= nch and len(bs) >= nch, prefix
    n = nslice * 32
    w64 = np.zeros(n, np.uint64)
    w64[:nch] = (bs[:nch].astype(np.uint64) << 32) | (sh[:nch].astype(np.uint64) << 16) | m0[:nch].astype(np.uint64)
    return cc_header(CC_PRM, stage, tgt, n) + w64.astype("<u8").tobytes()


for li in range(L):
    ldir = os.path.join(VEC, f"L{li:02d}")
    for name, sid, N in PRM_STAGES:
        put(SEC_PRM, prm_blob(os.path.join(ldir, name), sid, li, N, N // 32), layer=li, stage=sid, aux0=N,
            name=f"L{li:02d}_prm_{name}")
put(SEC_PRM, prm_blob(os.path.join(VEC, "FRONT", "wpe"), 14, 0, D, D // 32), layer=0, stage=14, aux0=D, name="prm_wpe")
put(SEC_PRM, prm_blob(os.path.join(VEC, "BACK", "whead"), 15, 0, NCLS, 32), layer=0, stage=15, aux0=NCLS, name="prm_whead")

# ---- LN blobs (1, 2 per layer; 7 final) -------------------------------------
def ln_blob(prefix, typ, tgt):
    g = rd_memh(prefix + "_g.memh", 18, signed=False)
    b = rd_memh(prefix + "_b.memh", 32, signed=False)
    assert len(g) == D and len(b) == D, prefix
    w64 = (b.astype(np.uint64) << 32) | g.astype(np.uint64)
    return cc_header(typ, 0, tgt, D) + w64.astype("<u8").tobytes()


for li in range(L):
    ldir = os.path.join(VEC, f"L{li:02d}")
    put(SEC_LN, ln_blob(os.path.join(ldir, "ln1"), CC_LN1, li), layer=li, stage=1, aux0=D, name=f"L{li:02d}_ln1")
    put(SEC_LN, ln_blob(os.path.join(ldir, "ln2"), CC_LN2, li), layer=li, stage=2, aux0=D, name=f"L{li:02d}_ln2")
put(SEC_LN, ln_blob(os.path.join(VEC, "BACK", "lnf"), CC_LNF, 0), layer=0, stage=7, aux0=D, name="lnf")

# ---- alpha blobs ------------------------------------------------------------
for li in range(L):
    ldir = os.path.join(VEC, f"L{li:02d}")
    ln1a = rd_memh(os.path.join(ldir, "ln1_a.memh"), 2, signed=False)
    ln2a = rd_memh(os.path.join(ldir, "ln2_a.memh"), 2, signed=False)
    r1ao = rd_memh(os.path.join(ldir, "res1_ao.memh"), 2, signed=False)
    r2an = rd_memh(os.path.join(ldir, "res2_an.memh"), 2, signed=False)
    if li + 1 < L:
        nxt = rd_memh(os.path.join(VEC, f"L{li+1:02d}", "ln1_a.memh"), 2, signed=False)
        assert np.array_equal(nxt, r2an), f"L{li}: res2_an != L{li+1} ln1_a"
    else:
        lnfa = rd_memh(os.path.join(VEC, "BACK", "lnf_a.memh"), 2, signed=False)
        assert np.array_equal(lnfa, r2an), "L11: res2_an != final-LN alpha"
    alpha = ((r2an << 6) | (r1ao << 4) | (ln2a << 2) | ln1a).astype(np.uint8)
    put(SEC_ALPHA, cc_header(CC_ALPHA, 0, li, D // 8) + alpha.tobytes(), layer=li, aux0=D // 8, name=f"L{li:02d}_alpha")

# ---- GELU LUTs (once) -------------------------------------------------------
glut = b"".join(bytes(int(v) & 0xFF for v in rd_memh(os.path.join(VEC, f"L{li:02d}", "gelu_tab.memh"), 8, signed=False))
                for li in range(L))
assert len(glut) == L * 256
put(SEC_GELU, cc_header(CC_GELU, 0, 0, len(glut) // 8) + glut, aux0=len(glut) // 8, name="gelu_luts")

# ---- row loads (type 5) -----------------------------------------------------
def rows_blob(path, dst, ntok, width=None):
    width = width or D                                  # pixel rows are PE_K wide
    v = rd_memh(path, 8, signed=False).astype(np.uint8)
    assert len(v) >= ntok * width, path
    data = v[:ntok * width].tobytes()
    return cc_header(CC_ROWS, dst, 0, ntok * (width // 32) * 4) + data


put(SEC_ROWS, rows_blob(os.path.join(VEC, "FRONT", "pos_u8.memh"), 0, M), layer=0, stage=0, aux0=M, name="front_pos_to_x")
put(SEC_ROWS, rows_blob(os.path.join(VEC, "FRONT", "pix_u8.memh"), PIX_DST, M, PE_K), layer=0, stage=1, aux0=M, name="front_pix")
put(SEC_ROWS, rows_blob(os.path.join(VEC, "FRONT", "embed_gold.memh"), CLS_DST, 1), layer=0, stage=2, aux0=1, name="front_cls")
put(SEC_ROWS, rows_blob(os.path.join(VEC, "g_x.memh"), 0, M), layer=1, stage=0, aux0=M, name="g_x_to_x (no-front mode)")

# ---- lcon CSR words (CSR 0x0C), in the order the host writes them ----------
SLOTS = ["ln1_m0", "ln1_sh", "ln2_m0", "ln2_sh", "ln1_zp", "ln1_zpin", "ln2_zp", "ln2_zpin",
         "sx_m0", "sx_sh", "sx_zp", None, None, "ctx_m0", "ctx_sh", "ctx_zp", "zp_wo_out",
         "zp_fc2_out", "r1_m0a", "r1_m0b", "r1_ts", "r1_zpo", "r1_zpy", "r1_zpn",
         "r2_m0a", "r2_m0b", "r2_ts", "r2_zpo", "r2_zpy", "r2_zpn"]
lcv = {k: rd_memh(os.path.join(VEC, f"lcon_{k}.memh"), 32, signed=False) for k in SLOTS if k}
czlo = rd_memh(os.path.join(VEC, "lcon_cz_lo.memh"), 32, signed=False)
czhi = rd_memh(os.path.join(VEC, "lcon_cz_hi.memh"), 32, signed=False)
f_cons = rd_memh(os.path.join(VEC, "FRONT", "front_consts.memh"), 18, signed=False)
b_cons = rd_memh(os.path.join(VEC, "BACK", "back_consts.memh"), 16, signed=False)
assert len(f_cons) == 7 and len(b_cons) == 5


def lcon_word(page, slot, v):
    return ((int(v) & 0x3FFFF) << 14) | ((page & 0xF) << 5) | (slot & 0x1F)


words = []
for li in range(L):
    cz = (int(czhi[li]) << 32) | int(czlo[li])
    for slot, key in enumerate(SLOTS):
        if slot == 11:
            v = cz & 0xFFFF
        elif slot == 12:
            v = (cz >> 16) & 0x1FFFF
        else:
            v = int(lcv[key][li]) & 0x3FFFF
        words.append(lcon_word(li, slot, v))
for s in range(6):
    words.append(lcon_word(12, 18 + s, f_cons[s]))
words.append(lcon_word(12, 17, f_cons[6]))
words.append(lcon_word(13, 0, b_cons[0])); words.append(lcon_word(13, 1, b_cons[1]))
words.append(lcon_word(13, 4, b_cons[2])); words.append(lcon_word(13, 5, b_cons[3]))
words.append(lcon_word(13, 17, b_cons[4]))
put(SEC_LCON, np.array(words, np.uint32).astype("<u4").tobytes(), aux0=len(words), name="lcon_csr_words")

# ---- expected outputs -------------------------------------------------------
yg = rd_memh(os.path.join(VEC, "L11", "y_gold.memh"), 8, signed=False).astype(np.uint8).tobytes()
assert len(yg) == M * D
put(SEC_YGOLD, yg, aux0=M * D, name="y_gold_L11")
lg = rd_memh(os.path.join(VEC, "BACK", "logits_gold.memh"), 8, signed=False).astype(np.uint8).tobytes()
assert len(lg) == NCLS
put(SEC_LOGITS, lg, aux0=NCLS, name="logits_gold")

# ---- directory + file ---------------------------------------------------------
hdr = struct.pack("<4I", MAGIC, 1, len(dirs), 0)
head = align64(hdr + b"".join(struct.pack("<8I", *d) for d in dirs))
base = len(head)
dirs2 = [(d[0], d[1], d[2], d[3] + base, d[4], d[5], d[6], d[7]) for d in dirs]
for s in man["sections"]:
    s["offset"] += base
total = base + len(blob)
head = align64(struct.pack("<4I", MAGIC, 1, len(dirs2), total) + b"".join(struct.pack("<8I", *d) for d in dirs2))
assert len(head) == base
img = head + bytes(blob)
man["total_bytes"] = len(img)
man["kv_plane_bytes"] = (DA // 32) * M * 32          # one captured K or V plane ([cg][tok] x 32 B)
man["attn_rows_per_head"] = 2 * 4 * R * BP * C   # QKt 512 + SV 512 rows at C=2 (built by the PS)
man["y_bytes"] = M * DW * 32
name = os.environ.get("IMG", "vite_c2.img")
open(os.path.join(OUT, name), "wb").write(img)
json.dump(man, open(os.path.join(OUT, name.replace(".img", "_manifest.json")), "w"), indent=1)
nw = sum(s["bytes"] for s in man["sections"] if s["id"] in (SEC_W0, SEC_W1))
print(f"image: {len(img)/2**20:.1f} MB, {len(dirs2)} sections -> {OUT}/{name}")
print(f"weights {nw/2**20:.1f} MB (PE + 12 x segA/segB + HEAD), lcon words {len(words)}, C={C}")
