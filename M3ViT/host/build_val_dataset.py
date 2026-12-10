#!/usr/bin/env python3
"""build_val_dataset.py -- SD file m3vit/val500.bin for the M3ViT board validation run (build_boot.sh val500), WLV1
layout as for ViT-B. env NPZ = the per-image outputs of the integer model on the 500 Cityscapes validation images, written
by golden/int_model.py with --board-out (golden/run_export.sh flags). The board run used md5 a102bdb3.
Record: +0 u32 val_index, +4 0, +8 0, +16 u64 fnv1a64(layer-11 x, 129 x 192 u8), +32 logits field unused (zeros),
+1088 type-5 pixel blob = the image's front_pix format (16-B header, dst B, 129 rows x 768 B, row 0 = 128).
Self-check: record SELF_IDX (default 0 = the export image) == sim/image/m3_c2.img front_pix and y_gold_L11.
Output: val/m3vit/val500.bin."""
import hashlib
import json
import os
import struct

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(H, "..")
d = np.load(os.environ["NPZ"])
pix, x, idx = d["pix_u8"], d["x_u8"], d["index"]
N, M, D, PE_K = pix.shape[0], 129, 192, 768
assert pix.shape[1:] == (M - 1, PE_K) and x.shape[1:] == (M, D), (pix.shape, x.shape)
hdr = struct.pack("<QQ", (0xC0DE << 48) | (5 << 44) | (2 << 40) | (M * (PE_K // 32) * 4), 0)
PB = 16 + M * PE_K; PO = 1088; RB = (PO + PB + 63) // 64 * 64


def fnv(b):
    h = 0xCBF29CE484222325
    for c in b:
        h = ((h ^ c) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def blob(i):
    p = np.full((M, PE_K), 128, np.uint8); p[1:] = pix[i]
    return hdr + p.tobytes()


IMGF = os.path.join(E, "sim", "image", "m3_c2.img")   # the memory image of the board run
img = open(IMGF, "rb").read()
mj = json.load(open(IMGF.replace(".img", "_manifest.json")))
man = {s["name"]: s for s in mj["sections"]}
sec = lambda n: img[man[n]["offset"]:man[n]["offset"] + man[n]["bytes"]]
SI = int(os.environ.get("SELF_IDX", "0"))
assert int(idx[SI]) == SI
assert blob(SI) == sec("front_pix"), f"pixel blob of val index {SI} != board image"
assert x[SI].tobytes() == sec("y_gold_L11"), f"layer-11 x of val index {SI} != board image"
print(f"self-check OK: val index {SI} == board image m3_c2.img (md5 {hashlib.md5(img).hexdigest()})")
OUTD = os.path.join(H, "val", "m3vit"); os.makedirs(OUTD, exist_ok=True)
out = os.path.join(OUTD, "val500.bin")
with open(out, "wb") as f:
    f.write(struct.pack("<6I", 0x31564C57, 1, N, RB, PB, PO).ljust(64, b"\0"))
    for i in range(N):
        r = bytearray(RB)
        r[:16] = struct.pack("<4I", int(idx[i]), 0, 0, 0)
        r[16:24] = struct.pack("<Q", fnv(x[i].tobytes()))
        r[PO:PO + PB] = blob(i)
        f.write(r)
print(f"{out}: {N} images, {64 + N * RB} bytes (record {RB} B, pixel blob {PB} B at +{PO}), x hash over {M}x{D} B")
