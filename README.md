# A Real-Time Weight-Loop Vision Transformer Accelerator on the ZCU102

![Graphical abstract: ViT-B inference from image to class, the design-time assumptions and the deployed design, the hardware deployment on the ZCU102, and the on-board results (28.87 ms per image, 108.0 GOP/s/W, bit-exact on 1,000 images)](docs/graphical_abstract.png)

Source code, test benches and board programs for the article
"From Design-Time Evaluation to Hardware Deployment: A Real-Time Weight-Loop Vision Transformer Accelerator for
Edge Inference".

Each folder holds one design and everything needed to reproduce the numbers that Table VI of the article reports
for it.

| Folder | Design |
|---|---|
| `ViT-B/` | the ViT-B accelerator |
| `ViT-S_ViT-Tiny/` | the same accelerator for ViT-S and ViT-Tiny |
| `M3ViT/` | the same accelerator for the M3ViT encoder (mixture of experts) |

All designs run on the ZCU102 (XCZU9EG) at 200 MHz with W8A8 arithmetic, and every output is bit-exact against
the integer reference model.

## Results

Measured on the ZCU102 board (Table VI of the article). The latency is end to end for one image, and the power is
the sum of the 18 supply rails of the board while the accelerator runs.

| Model | Precision | Clock (MHz) | Latency (ms) | Throughput (GOP/s) | Power (W) | Energy (mJ/image) | Efficiency (GOP/s/W) |
|---|---|---|---|---|---|---|---|
| ViT-Tiny | W8A8 | 200 | 4.02 | 624 | 9.75 | 39 | 64.0 |
| ViT-S | W8A8 | 200 | 10.30 | 893 | 10.69 | 110 | 83.5 |
| M3ViT encoder | W8A8 | 200 | 18.85 | 83 | 10.90 | 205 | 7.6 |
| ViT-B | W8A8 | 200 | 28.87 | 1,217 | 11.27 | 325 | 108.0 |

## Resources

Complete system on the XCZU9EG after place and route (accelerator, DMA engines and AXI interconnect). The share of
the device is in parentheses.

| Model | LUT | FF | Block RAM tiles | DSP |
|---|---|---|---|---|
| ViT-Tiny | 106,420 (38.8 %) | 121,805 (22.2 %) | 242.5 (26.6 %) | 2,188 (86.8 %) |
| ViT-S | 104,400 (38.1 %) | 122,184 (22.3 %) | 290.5 (31.9 %) | 2,182 (86.6 %) |
| M3ViT encoder | 106,523 (38.9 %) | 121,466 (22.2 %) | 207.5 (22.8 %) | 2,188 (86.8 %) |
| ViT-B | 106,403 (38.8 %) | 121,644 (22.2 %) | 391 (42.9 %) | 2,182 (86.6 %) |

## How to run a design

The steps are the same for the three designs. Run them from the design folder. The README of each design gives the
exact commands and the expected output of every step.

| Step | Command | Result | Time |
|---|---|---|---|
| 1. Generate the test data | `bash golden/run_export.sh`, then `golden/gen_vectors.py` and `host/build_image.py` | expected values of every layer (`sim/vectors/`) and the SD-card memory image (`sim/image/`) | about 25 minutes for ViT-B |
| 2. Simulate the design | `bash sim/run_sim.sh` | every layer and the output bit-exact, total cycle count | 1 to 6 hours |
| 3. Build the bitstream | `bash vivado/run_build.sh` | routed design at 200 MHz, bitstream and XSA in `vivado/out/` | 1 to 1.5 hours |
| 4. Build the SD card | `bash host/build_boot.sh <APP>` | `BOOT.BIN` and the SD-card folder in `host/out/` | a few minutes |
| 5. Run on the board | copy the files to the SD card, boot from SD, read the UART at 115200 baud | latency, bit-exact check, power rails | a few minutes |

Step 3 does not need steps 1 and 2: the bitstream can be built directly. Step 2 needs the test data of step 1, and
step 4 needs the memory image of step 1 and the build of step 3.

## Folder layout

Every design folder has the same layout.

| Subfolder | Content |
|---|---|
| `rtl/` | the accelerator (Verilog) |
| `golden/` | the integer reference model that produces the expected outputs and the test vectors |
| `sim/` | the test benches and the run scripts |
| `vivado/` | the build script of the complete system (processing system, DMA engines, accelerator) and its constraints |
| `host/` | the bare-metal board programs, the scripts for BOOT.BIN and the SD card, and the UART logs of our board runs |

### RTL layout

The `rtl/` folder of every design has the same files. `rtl/vit_wl_params.vh` fixes the configuration and the model
shape. The modules are grouped by function.

| Folder | Modules |
|---|---|
| `system/` | `wl_top_axi` (top of the accelerator in the block design: AXI-Lite registers, AXI-Stream ports), `wl_system` (stream buffers and DMA interface), `wl_accel_core` (sequencer, array and nonlinear units connected together) |
| `control/` | `wl_sequencer` (layer and stage control), `wl_seq_coproc` (residual, LayerNorm and softmax control), `wl_seq_route` (write routing of the GEMM results) |
| `array/` | `wl_proj_engine` (the GEMM engine), `wlcu_grid`, `wlcu_column`, `wlcu` (the weight-loop computing units), `dsp_cascade` (eight DSP48E2 blocks in a cascade), `di8mac_pack`, `wl_ctrl`, `wl_requant`, `wl_merge_write` |
| `nonlinear/` | `wl_softmax`, `wl_softmax_lane`, `wl_layernorm`, `wl_ln_stats`, `wl_ln_tail`, `wl_ln_apply` (with the tables `ln_sqrt_tab.vh`, `ln_recip_tab.vh`), `wl_gelu`, `wl_gelu_lut`, `wl_residual`, `wl_vcolsum` |
| `memory/` | `wl_fmbuf` (feature-map buffer), `wl_tpose32` (transpose buffer) |

## Requirements

- Vivado 2024.1. The simulator (xsim) needs no licence. The builds need a licence for the XCZU9EG.
- Vitis 2024.1 for the board programs.
- A ZCU102 board for step 5.
- For step 1: Python 3 with PyTorch, torchvision and timm, the FQ-ViT code, and the datasets and pretrained weights
  of the models. The scripts in `golden/` read their locations from environment variables (`FQVIT_DIR`,
  `IMAGENET_DIR`, `IMAGENET_SUBSET`, `CITYSCAPES_DIR`, `M3VIT_W`).

## What is not in the repository

- Build outputs (Vivado projects, Vitis workspaces, simulator folders). The scripts recreate them in `out/` folders.
- The test vectors and the memory images (about 1 GB). Step 1 generates them.
- Bitstreams. Step 3 builds them.
- The validation files of the board runs (`val1k.bin`, `val500.bin`). They contain ImageNet and Cityscapes images,
  which we cannot redistribute. `host/build_val_dataset.py` rebuilds them from the datasets.

## Notes

- The UART logs in `host/board_logs/` are the original ones of our board runs.
- The designs use 87 % of the DSP blocks of the device, so the timing result depends on the placement of the DSP
  blocks and block RAMs. Each `vivado/xdc/macro_sites*.xdc` holds their sites in the build measured on the board,
  and `run_build.sh` uses it by default.
- In the code comments, "the reference design" is the weight-loop accelerator that the article compares with.
