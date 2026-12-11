# M3ViT encoder on the ZCU102 (Table VI, row "This work, M3ViT")

The encoder of M3ViT (Edge-MoE), a mixture-of-experts vision transformer: 129 tokens per 128 x 256 input image
(128 patches of 16 x 16 pixels and one class token), embedding width 192, 3 heads, 12 layers, 6 of them
mixture-of-experts layers with 16 experts (hidden width 384) and top-2 selection, W8A8.

The design is the ViT-S / ViT-Tiny accelerator of `../ViT-S_ViT-Tiny/` with four files changed for the mixture of
experts. The sequencer pauses after LayerNorm 2 of a mixture-of-experts layer and after each expert; the PS program
computes the gate, chooses the two experts per token, calls the accelerator once per active expert on that expert's
tokens, and combines the results weighted by the gate scores. The configuration and the shape are fixed in
`rtl/vit_wl_params.vh`; no compile switches have to be chosen.

| Folder | What it gives | Article numbers |
|---|---|---|
| `rtl/` | the accelerator (Verilog), the sources of the board bitstream | |
| `vivado/` | `run_build.sh` builds the complete system and the bitstream | 200 MHz, DSP 2,188 |
| `host/` | the board program (A53, bare metal, including the mixture-of-experts steps), the SD-image builder, the board logs | 18.85 ms, 10.90 W, 205 mJ; 500 Cityscapes validation images bit-exact |
| `sim/` | main test: `run_sim.sh`, the system-level simulation with a model of the PS program | 12 layers and all expert results bit-exact |
| `golden/` | the integer reference model that produced the expected outputs and the test vectors | |

## Requirements

- Vivado 2024.1 and Vitis 2024.1. Set `XILINX_VIVADO_SETTINGS` if Vivado is not installed in
  `/tools/Xilinx/Vivado/2024.1`.
- For step 1 only: Python 3 with PyTorch, torchvision and timm, the FQ-ViT code (`FQVIT_DIR`), the M3ViT weights of
  Edge-MoE (github.com/sharc-lab/Edge-MoE, folder `weights/`, path in `M3VIT_W`) and Cityscapes (`CITYSCAPES_DIR`).

## How to run

Run every command from this folder (`M3ViT/`).

### Step 1. Generate the test data

```bash
bash golden/run_export.sh                   # integer model -> golden/out_export/m3_gf/golden_v2.npz
python3 golden/gen_vectors.py golden/out_export/m3_gf/golden_v2.npz sim/vectors/vec_m3
VEC=sim/vectors/vec_m3 OUT=sim/image IMG=m3_c2.img python3 host/build_image.py
```

`golden/int_model.py` is the integer model of the encoder in the accelerator's arithmetic. `m3vit_model.py` and
`m3vit_float.py` load the released float32 encoder weights. `gen_vectors.py` turns an export into the test vectors,
replaying every PS step and every expert. `calib_M3ViT.pt` holds the calibration of the board runs.

### Step 2. Simulate the design

```bash
bash sim/run_sim.sh
```

Expected in `sim/out/sysimg/xsim_sysimg.log`: `L00` to `L11` PASS (x 0, MoE checks 0), `SYS_IMG_M3 PASS` and
`TOTAL CYCLES 1208272`. The run takes about two hours. In the simulation the PS steps take no time (6.04 ms of
accelerator time). On the board the PS program adds the gate, the top-2 choice and the combine of every
mixture-of-experts layer (18.85 ms in total).

### Step 3. Build the bitstream

```bash
bash vivado/run_build.sh
```

Expected at the end of `vivado/out/bd_f200/build.log`: `BUILD MACRO SITES: 2427 of 2427 ...` and
`BUILD-DONE legal=1 route_errors=0 wns=` with a positive value. The build takes about one hour and writes the
bitstream and `system.xsa` to `vivado/out/bd_f200/`.

Settings: two WLCU columns, accelerator clock 199.98 MHz (MMCM), per-WLCU placement blocks, placer ExtraTimingOpt,
router AlternateCLBRouting. `run_build.sh` fixes the DSP blocks and block RAMs at the sites of the board build
(`vivado/xdc/macro_sites.xdc`). The Vivado build instantiates the DSP48E2 primitive (`DSP_PRIM`).
The build also sets `WL_WREP=1` and `WL_WCHAIN` (one copy of the weight words per WLCU and a pipelined weight chain,
used for timing closure); the simulation runs with the header defaults.

### Step 4. Build the SD card

```bash
bash host/build_boot.sh board
```

`host/build_boot.sh APP` builds BOOT.BIN and the SD-card folder from the XSA and the bitstream of step 3 (or set
`XSA` and `BIT`).

| APP | Program | What it does |
|---|---|---|
| `board` | `host/app/main.c` | latency, bit-exact check of the encoder output, power rails |
| `power_c` | `host/app_power_c/main.c` | the loop with the phase timing used for the energy per inference |
| `val500` | `host/app/main.c` with `VAL_RUN=1` | 500 Cityscapes validation images, checked through hashes of the final encoder output |

The validation run needs `val500.bin`: `host/build_val_dataset.py` (env `NPZ`) builds it from the outputs of the
integer model on the 500 images (`--board-out` of `golden/int_model.py`). Pass it as `VAL=...`.

### Step 5. Run on the board

1. Copy `host/out/<APP>/sd/BOOT.BIN` and the folder `host/out/<APP>/sd/m3vit/` to the FAT partition of the SD card.
2. Set the boot mode of the ZCU102 to SD (SW6) and power on.
3. Read the UART at 115200 baud.

Expected for `board`: `RESULT       : PASS (bit-exact layer-11 x)` and `engine time  : 18.853 ms`. The logs of our
runs and their summary are in `host/board_logs/`.
