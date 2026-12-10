#!/usr/bin/env python3
"""build_val_dataset.py -- SD file vite/val1k.bin for the board validation run (app_val1k, build_boot.sh val1k).
Input: env NPZ, the per-image outputs of the integer model on the 1,000 validation images (one per class), written by
../golden/run_board_val.sh. Output: val/val1k.bin (env VALOUT renames it). The board run used md5 de8e7312.
Layout (little-endian): 64-B header {magic 'WLV1', version 1, N, rec_bytes, pix_bytes, pix_offset}, then N records:
  +0 u32 val_index, +4 u32 label, +8 u32 gold_pred, +16 u64 fnv1a64(final x), +32 u8 logits[1000],
  +pix_offset: type-5 control blob for the patch rows, byte-identical in format to the image's front_pix_to_A.
Self-check: the record of val index 1 must equal the sections of the memory image (pixel blob, y_gold, logits)."""
import json, os, struct, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.environ.get("NPZ", os.path.join(H, "..", "golden", "out_board_val", "board_val1k.npz")))
pix, x, lg, lab = d["pix_u8"], d["x_u8"], d["logits_u8"], d["label"]
N = pix.shape[0]; assert pix.shape[1:] == (196, 768) and x.shape[1:] == (197, 768) and lg.shape[1:] == (1000,), (pix.shape, x.shape, lg.shape)
M, DW, D = 197, 24, 768
hdr = struct.pack("<QQ", (0xC0DE << 48) | (5 << 44) | (1 << 40) | (M * DW * 4), 0)
PB = 16 + M * D; PO = 1088; RB = (PO + PB + 63) // 64 * 64
def fnv(b):
    h = 0xCBF29CE484222325
    for c in b: h = ((h ^ c) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h
def blob(i):
    p = np.full((M, D), 128, np.uint8); p[1:] = pix[i]
    return hdr + p.tobytes()
IMGF = os.path.join(H, "..", "sim", "image", "vite_c2_gf.img")   # the memory image of the board runs
img = open(IMGF, "rb").read()
man = {s["name"]: s for s in json.load(open(IMGF.replace(".img", "_manifest.json")))["sections"]}
sec = lambda n: img[man[n]["offset"]:man[n]["offset"] + man[n]["bytes"]]
assert blob(1) == sec("front_pix_to_A"), "pixel blob of val index 1 != certified image"
assert x[1].tobytes() == sec("y_gold_L11"), "final x of val index 1 != certified image"
assert lg[1].tobytes() == sec("logits_gold"), "logits of val index 1 != certified image"
print("self-check OK: val index 1 == certified image (pixels, final x, logits)")
os.makedirs(os.path.join(H, "val"), exist_ok=True)
out = os.path.join(H, "val", os.environ.get("VALOUT", "val1k.bin"))
pred = lg.argmax(1)
with open(out, "wb") as f:
    f.write(struct.pack("<6I", 0x31564C57, 1, N, RB, PB, PO).ljust(64, b"\0"))
    for i in range(N):
        r = bytearray(RB)
        r[:16] = struct.pack("<4I", i, int(lab[i]), int(pred[i]), 0)
        r[16:24] = struct.pack("<Q", fnv(x[i].tobytes()))
        r[32:1032] = lg[i].tobytes()
        r[PO:PO + PB] = blob(i)
        f.write(r)
ties = int(((lg == lg.max(1, keepdims=True)).sum(1) > 1).sum())
print(f"{out}: {N} images, {64 + N * RB} bytes; integer-model hits (first-max rule) {int((pred == lab).sum())}; images whose top code is tied {ties}; labels distinct {len(set(lab.tolist()))}")
