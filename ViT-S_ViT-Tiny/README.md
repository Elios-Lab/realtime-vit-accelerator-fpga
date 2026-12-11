# ViT-S and ViT-Tiny on the ZCU102 (Table VI, rows "This work, ViT-S" and "This work, ViT-Tiny")

One design for both models. It is the ViT-B accelerator of `../ViT-B/` with six files changed so that the
embedding width can be smaller than 768: the patch embedding (input width 768, output width D), the LayerNorm
block for small widths, and the K/V-capture timing (`rtl/control/wl_sequencer.v`).
The model is chosen with one define, `VIT_SMALL` (ViT-S: D 384, 6 heads, DFF 1536) or `VIT_TINY` (ViT-Tiny: D 192,
3 heads, DFF 768). The scripts set it from their argument `s` or `t`. Everything else is fixed in
`rtl/vit_wl_params.vh`.

| Folder | What it gives | Article numbers |
|---|---|---|
| `rtl/` | the accelerator (Verilog) | |
| `golden/` | the integer reference models that produce the expected outputs and the test vectors | |
| `sim/` | `run_sim.sh s|t`, the system-level simulation fed the SD-card memory image | 12 layers and logits bit-exact |
| `vivado/` | `run_build.sh s|t` builds the complete system and the bitstream | 200 MHz; DSP 2,182 (ViT-S), 2,188 (ViT-Tiny) |
| `host/` | the board programs (A53, bare metal), the SD-image builder, the board logs | ViT-S 10.30 ms, 10.69 W, 110 mJ; ViT-Tiny 4.02 ms, 9.75 W, 39 mJ; 1,000 images bit-exact each |

## Requirements

- Vivado 2024.1 and Vitis 2024.1. Set `XILINX_VIVADO_SETTINGS` if Vivado is not installed in
  `/tools/Xilinx/Vivado/2024.1`.
- For step 1 only: Python 3 with PyTorch, torchvision and timm, the FQ-ViT code (`FQVIT_DIR`) and ImageNet
  (`IMAGENET_SUBSET`, `IMAGENET_DIR`).

## How to run

Run every command from this folder (`ViT-S_ViT-Tiny/`). The commands show ViT-S. For ViT-Tiny replace `s` by `t`,
`golden/ViT-S` by `golden/ViT-Tiny`, `vits_gf` by `vitt_gf`, `vec_vits_gf` by `vec_vitt_gf` and `vits_c2.img` by
`vitt_c2.img`.

### Step 1. Generate the test data

```bash
bash golden/ViT-S/run_export.sh       # integer model -> golden/ViT-S/out_export/vits_gf/golden_v2.npz
python3 golden/gen_vectors.py golden/ViT-S/out_export/vits_gf/golden_v2.npz sim/vectors/vec_vits_gf
VEC=sim/vectors/vec_vits_gf OUT=sim/image IMG=vits_c2.img python3 host/build_image.py
```

ViT-S uses the fine-tuned checkpoint `golden/ViT-S/checkpoint/ViT-S_finetuned.safetensors` with its calibration.
ViT-Tiny uses the timm `vit_tiny_patch16_224.augreg_in21k_ft_in1k` weights with the calibration
`golden/ViT-Tiny/calib_ViT-Tiny.pt`.

### Step 2. Simulate the design

```bash
bash sim/run_sim.sh s
```

| Model | Expected in `sim/out/sysimg_<s|t>/xsim_sysimg.log` | Run time |
|---|---|---|
| ViT-S | `L00` to `L11` 0 mismatches, `LOGITS: PASS (0)`, `TOTAL CYCLES 1796969` | about 2.5 hours |
| ViT-Tiny | `L00` to `L11` 0 mismatches, `LOGITS: PASS (0)`, `TOTAL CYCLES 660697` | about 1 hour |

The simulation counts the accelerator cycles with the PS steps taking no time. The board latency (10.30 ms and
4.02 ms) adds the time of the PS program and the DMA transfers.

### Step 3. Build the bitstream

```bash
bash vivado/run_build.sh s
```

Expected at the end of `vivado/out/bd_s_f200/build.log`: `BUILD MACRO SITES: N of N ...` (2,504 cells for ViT-S,
2,464 for ViT-Tiny) and `BUILD-DONE legal=1 route_errors=0 wns=` with a positive value. The build takes about one
hour and writes the bitstream and `system.xsa` to `vivado/out/bd_s_f200/`.

Settings: two WLCU columns, accelerator clock 199.98 MHz (MMCM), per-WLCU placement blocks, placer ExtraTimingOpt,
router AlternateCLBRouting. `run_build.sh` fixes the DSP blocks and block RAMs at the sites of the board builds
(`vivado/xdc/macro_sites_ViT-S.xdc`, `macro_sites_ViT-Tiny.xdc`). The Vivado build instantiates the DSP48E2
primitive (`DSP_PRIM`); the simulation uses the behavioural model, which `../ViT-B/sim/run_dsp_cascade.sh`
shows to be identical.

### Step 4. Build the SD card

```bash
bash host/build_boot.sh s board
```

`host/build_boot.sh MODEL APP` builds BOOT.BIN and the SD-card folder from the XSA and the bitstream of step 3 (or
set `XSA` and `BIT`).

| APP | Program | What it does |
|---|---|---|
| `board` | `host/app/main.c` | latency, bit-exact check of the encoder output and the logits, 108-iteration loop with the power rails |
| `power_c` | `host/app_power_c/main_ViT-S.c`, `main_ViT-Tiny.c` | the same loop with the phase timing used for the energy per inference |
| `val1k` | `host/app/main.c` with `VAL_RUN=1` | 1,000 validation images, each checked bit for bit against the integer model |

The validation run needs `val1k.bin`: `host/build_val_dataset.py` (env `MODEL`, `NPZ`) builds it from the outputs of
the integer model on the 1,000 images (`--board-out` of `golden/ViT-S/int_model.py` or
`golden/ViT-Tiny/int_model.py`). Pass it as `VAL=...`.

### Step 5. Run on the board

1. Copy `host/out/vit<MODEL>_<APP>/sd/BOOT.BIN` and the folder `vit<MODEL>/` next to it to the FAT partition of
   the SD card.
2. Set the boot mode of the ZCU102 to SD (SW6) and power on.
3. Read the UART at 115200 baud.

Expected for `board`: `RESULT       : PASS (bit-exact x + logits)` and `engine time  : 10.299 ms` (ViT-S) or about
4.02 ms (ViT-Tiny). The logs of our runs and their summary are in `host/board_logs/`.
