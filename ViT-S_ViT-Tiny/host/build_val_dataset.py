#!/usr/bin/env python3
"""build_val_dataset.py -- SD file vit<m>/val1k.bin for the ViT-S / ViT-Tiny board validation run (build_boot.sh <m> val1k).
env MODEL=s|t, NPZ = the per-image outputs of the integer model on the 1,000 validation images (one per class, the same
images as ViT-B), written by golden/ViT-S or golden/ViT-Tiny int_model.py with --board-out (flags of its run_export.sh).
Output: val/vit<m>/val1k.bin. The board runs used md5 4baf09bc (ViT-S) and c56e9af5 (ViT-Tiny).
Layout (little-endian, = ViT-B WLV1): 64-B header {magic 'WLV1', version 1, N, rec_bytes, pix_bytes, pix_offset}, then N records:
  +0 u32 val_index, +4 u32 label, +8 u32 gold_pred, +16 u64 fnv1a64(final x, 197 x D bytes), +32 u8 logits[1000],
  +pix_offset: type-5 control blob for the patch rows, byte-identical in format to the image's 'front_pix' section
  (PE_K = 768 > D -> destination region B = stage nibble 2; 197 rows x 768 B, row 0 = 128).
Self-check: the record of the image's own val index (ViT-S 0, ViT-Tiny 1: the validation index of the test image in sim/image/vit<m>_c2.img)
must equal that image's sections front_pix, y_gold_L11, logits_gold byte for byte."""
import json, os, struct, hashlib
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(H, "..")
MODEL = os.environ["MODEL"]; assert MODEL in ("s", "t"), MODEL
D = {"s": 384, "t": 192}[MODEL]
d = np.load(os.environ["NPZ"])
pix, x, lg, lab = d["pix_u8"], d["x_u8"], d["logits_u8"], d["label"]
N = pix.shape[0]
assert pix.shape[1:] == (196, 768) and x.shape[1:] == (197, D) and lg.shape[1:] == (1000,), (pix.shape, x.shape, lg.shape)
M, PE_K = 197, 768
PIX_DST = 2 if PE_K > D else 1
hdr = struct.pack("<QQ", (0xC0DE << 48) | (5 << 44) | (PIX_DST << 40) | (M * (PE_K // 32) * 4), 0)
PB = 16 + M * PE_K; PO = 1088; RB = (PO + PB + 63) // 64 * 64


def fnv(b):
    h = 0xCBF29CE484222325
    for c in b:
        h = ((h ^ c) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def blob(i):
    p = np.full((M, PE_K), 128, np.uint8); p[1:] = pix[i]
    return hdr + p.tobytes()


IMGF = os.path.join(E, "sim", "image", f"vit{MODEL}_c2.img")   # the memory image of the board runs
img = open(IMGF, "rb").read()
mj = json.load(open(IMGF.replace(".img", "_manifest.json")))
man = {s["name"]: s for s in mj["sections"]}
sec = lambda n: img[man[n]["offset"]:man[n]["offset"] + man[n]["bytes"]]
SI = int(os.environ.get("SELF_IDX", {"s": 0, "t": 1}[MODEL]))   # validation index of the test image in sim/image
assert blob(SI) == sec("front_pix"), f"pixel blob of val index {SI} != board image {IMGF}"
assert x[SI].tobytes() == sec("y_gold_L11"), f"final x of val index {SI} != board image"
assert lg[SI].tobytes() == sec("logits_gold"), f"logits of val index {SI} != board image"
print(f"self-check OK: val index {SI} == board image {os.path.basename(IMGF)} (md5 {hashlib.md5(img).hexdigest()}): "
      f"front_pix {len(sec('front_pix'))} B, y_gold_L11 {len(sec('y_gold_L11'))} B, logits_gold {len(sec('logits_gold'))} B")
OUTD = os.path.join(H, "val", f"vit{MODEL}")
os.makedirs(OUTD, exist_ok=True)
out = os.path.join(OUTD, os.environ.get("VALOUT", "val1k.bin"))
pred = lg.argmax(1)                                     # first-max rule = the app's strict '>' scan
with open(out, "wb") as f:
    f.write(struct.pack("<6I", 0x31564C57, 1, N, RB, PB, PO).ljust(64, b"\0"))
    for i in range(N):
        r = bytearray(RB)
        r[:16] = struct.pack("<4I", i, int(lab[i]), int(pred[i]), 0)
        r[16:24] = struct.pack("<Q", fnv(x[i].tobytes()))
        r[32:1032] = lg[i].tobytes()
        r[PO:PO + PB] = blob(i)
        f.write(r)
tied = np.nonzero((lg == lg.max(1, keepdims=True)).sum(1) > 1)[0]
tied_wrong = [int(i) for i in tied if pred[i] != lab[i] and lg[i, lab[i]] == lg[i].max()]
print(f"{out}: {N} images, {64 + N * RB} bytes (record {RB} B, pixel blob {PB} B at +{PO}); D={D}, pixel rows -> region "
      f"{'B' if PIX_DST == 2 else 'A'}")
print(f"integer-model hits (first-max rule) {int((pred == lab).sum())}/{N}; labels distinct {len(set(lab.tolist()))}; "
      f"labels == index {bool((lab == np.arange(N)).all())}")
print(f"images whose top logit code is tied: {len(tied)} {tied.tolist()}; of these, label among the tied but not first: {tied_wrong}")
