# ViT-B accelerator on the ZCU102 (Table VI, row "This work, ViT-B")

One design. Every ViT-B number of the article for the deployed accelerator comes from the code in `rtl/`, with the
configuration fixed in `rtl/vit_wl_params.vh`. No compile switches have to be chosen.

| Folder | What it gives | Article numbers |
|---|---|---|
| `rtl/` | the accelerator (Verilog) | |
| `golden/` | the integer reference model that produces the expected outputs and the test vectors | |
| `sim/` | `run_sim.sh`, the system-level simulation of the design, fed the SD-card memory image | 12 layers and logits bit-exact, 5,601,281 cycles (28.01 ms at 199.98 MHz) |
| `sim/` | `run_chain.sh` and `run_dsp_cascade.sh`, further tests of the same design | Table IV |
| `vivado/` | `run_build.sh` builds the complete system (PS, DMA engines, accelerator) and the bitstream | 200 MHz, 2,182 DSP blocks (Table III) |
| `host/` | the board programs (A53, bare metal), the UART logs of the board runs, `power_energy.py` | 28.87 ms, 11.27 W, 325 mJ, 108.0 GOP/s/W |

## Requirements

- Vivado 2024.1. The simulator (xsim) needs no licence. The build needs a Vivado licence for the XCZU9EG.
- Vitis 2024.1 for the board programs.
- Set `XILINX_VIVADO_SETTINGS` if Vivado is not installed in `/tools/Xilinx/Vivado/2024.1`.
- For step 1 only: Python 3 with PyTorch, torchvision and timm, the FQ-ViT code (`FQVIT_DIR`) and ImageNet
  (`IMAGENET_SUBSET`, `IMAGENET_DIR`).

## How to run

Run every command from this folder (`ViT-B/`).

### Step 1. Generate the test data

The test vectors (the expected values of every layer) and the SD-card memory image are not in the repository because
of their size. Generate them once:

```bash
bash golden/run_export.sh                      # integer model -> golden/out_export/vec (about 25 minutes on a CPU)
mkdir -p sim/vectors && cp -r golden/out_export/vec sim/vectors/vec_deployed_gfold
VEC=sim/vectors/vec_deployed_gfold OUT=sim/image IMG=vite_c2_gf.img python3 host/build_image.py
```

`run_export.sh` loads the calibration of the board runs (`golden/calib_ViT-B.pt`, `golden/zfold_ViT-B.json`), so the
result does not depend on the machine. Result: `sim/vectors/vec_deployed_gfold/` and `sim/image/vite_c2_gf.img`.

### Step 2. Simulate the design

```bash
bash sim/run_sim.sh
```

Expected in `sim/out/sysimg/xsim_sysimg.log`: `L00` to `L11` with 0 mismatches, `LOGITS: PASS (0)` and
`TOTAL CYCLES (start->done, CSR 0x14): 5601281`. The run takes about 6 hours.
The cycle count divided by the 199.98 MHz clock of the bitstream gives 28.01 ms. The log also prints a millisecond
value at the simulation's own 222.2 MHz reference clock; the article uses the cycle count.

### Step 3. Build the bitstream

```bash
bash vivado/run_build.sh 200
```

Expected at the end of `vivado/out/bd_f200/build.log`: `BUILD MACRO SITES: 2604 of 2604 ...` and
`BUILD-DONE legal=1 route_errors=0 wns=` with a positive value. The build takes about 1.5 hours and writes the
bitstream and `system.xsa` to `vivado/out/bd_f200/`.

Settings: two WLCU columns, accelerator clock 199.98 MHz (MMCM), per-WLCU placement blocks, placer ExtraTimingOpt,
router AlternateCLBRouting.

The design uses 86.6 % of the DSP blocks of the device, so the timing result depends on where the placer puts the
DSP blocks and the block RAMs. `run_build.sh` fixes them at the sites of the build in the article
(`vivado/xdc/macro_sites.xdc`, 2,604 cells, written by `vivado/dump_macro_xdc.tcl`), as UG1292 recommends for
a design that closed timing. All other cells are placed and routed again.

Results of the build in the article:

| | Build in the article |
|---|---|
| Route errors | 0 |
| WNS / WHS | +0.025 ns / +0.010 ns |
| DSP | 2,182 |
| Block RAM tiles | 391 |
| LUT | 106,403 |
| FF | 121,644 |

The slack and the LUT and FF counts of a new build can differ slightly from these values, because the physical
optimization steps depend on the placement.

### Step 4. Build the SD card

```bash
bash host/build_boot.sh board_power
```

It builds BOOT.BIN and the SD-card folder from the XSA and the bitstream of step 3 (or set `XSA` and `BIT`) and one
board program:

| APP | Program | What it does |
|---|---|---|
| `board_power` | `host/app_board_power/` | latency, bit-exact check of the encoder output and the logits, 108-iteration loop with the power rails |
| `power_c` | `host/app_power_c/` | the same loop with the phase timing used for the energy per inference |
| `val1k` | `host/app_val1k/` | 1,000 validation images, each checked bit for bit against the integer model |

The validation run needs `val1k.bin`: `golden/run_board_val.sh` computes the outputs of the integer model for the
1,000 images and `host/build_val_dataset.py` (env `NPZ`) packs them with the pixels. Pass it as
`VAL=host/val/val1k.bin bash host/build_boot.sh val1k`.

### Step 5. Run on the board

1. Copy `host/out/<APP>/sd/BOOT.BIN` and the folder `host/out/<APP>/sd/vite/` to the FAT partition of the SD card.
2. Set the boot mode of the ZCU102 to SD (SW6) and power on.
3. Read the UART at 115200 baud.

Expected for `board_power`: `RESULT       : PASS (bit-exact x + logits)` and `engine time  : 28.869 ms`, then the
power table of the 108-iteration loop. The logs of our runs are in `host/board_logs/`.

### Step 6. Recompute power and energy

```bash
python3 host/power_energy.py
```

It recomputes the power and energy values of the article (11.27 W, 325 mJ, 108.0 GOP/s/W) from the two board logs in
`host/board_logs/`.

## Further tests

| Command | What it checks | Expected |
|---|---|---|
| `bash sim/run_chain.sh deployed` | the engine alone, 12 layers, continuous weight stream | 12/12 bit-exact, 5,528,098 cycles |
| `bash sim/run_chain.sh deployed_gaps` | the same with pauses injected into the weight stream (test bench only) | 12/12 bit-exact, 5,853,353 cycles (+5.9 %) |
| `bash sim/run_chain.sh trace_L00`, `trace_L11` | per-stage cycles of the first and the last layer (Table IV) | bit-exact; patch embedding 28,728, final LayerNorm 318, classifier 34,324 cycles |
| `bash sim/run_dsp_cascade.sh` | the eight-DSP cascade: DSP48E2 primitive vs behavioural model vs exact dot products | 0 mismatches, PASS |

The simulations use the behavioural model of the DSP cascade. The Vivado build instantiates the DSP48E2
primitive (`DSP_PRIM`, set in `vivado/build.tcl`). `run_dsp_cascade.sh` shows that both give identical results.
