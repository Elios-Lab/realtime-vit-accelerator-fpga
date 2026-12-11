// ============================================================================
//  vit_wl_params.vh -- parameters of the weight-loop ViT accelerator core.
//  Plain Verilog include header. The array follows the reference design.
//  Device target: XCZU9EG.
// ============================================================================
`ifndef VIT_WL_PARAMS_VH
`define VIT_WL_PARAMS_VH

// ---- Deployed configuration --------------------------------------------------
//  The settings of the design measured on the ZCU102 (Table VI): two WLCU
//  columns (WL_C 2, below) and the four DSP-reduction switches. M3ViT encoder
//  shape: ViT-Tiny widths (D 192, 3 heads, DFF 768) and 129 tokens (128 x 256
//  input). The simulation needs no -d defines.
//  The Vivado build adds two timing-closure settings through EXTRA_DEFS of
//  vivado/run_build.sh: WL_WREP=1 (one weight-word copy per WLCU) and
//  WL_WCHAIN (pipelined weight chain, wlcu_grid.v).
`ifndef ABL_NO_SMX_TABLE
  `define SMX_TABLE    // softmax product table
`endif
`ifndef ABL_NO_LN_GFOLD
  `define LN_GFOLD     // LayerNorm gamma/beta folded into the next GEMM
`endif
`ifndef ABL_NO_LN16
  `define LN16         // LayerNorm apply at 16 lanes (needs RES16)
`endif
`ifndef ABL_NO_RES16
  `define RES16        // residual unit at 16 lanes
`endif
`define VIT_TINY
`define VIT_TOKENS 129

// ---- Datapath widths (reference design: INT8 W/A, 16-bit PMACV) ----
`define FM_W    8     // INT8 activation / feature-map element
`define W_W     8     // INT8 weight element
//  -d REF_EXACT builds the published arithmetic of the reference design
//  (16-bit saturating PMACV after every PE, 25-bit operand with the -128 gap)
//  for the like-for-like comparison. It is not bit-exact to the golden model
//  by design.
`ifdef REF_EXACT
`define PMACV_W 16
`endif
`ifndef PMACV_W
`define PMACV_W 24    // partial MAC accumulator width (reference design:
                      // 16-bit, saturating; here the accumulation is exact).
                      // The array-side patch embedding sums up to 4,741,637
                      // (50k census); the 24-bit limit 8,388,607 gives a
                      // 1.77x margin. Every other GEMM's final value fits in
                      // 22 bits. FC2's raw -128-recenter drift wraps by
                      // design and rq_wrap (generic in PMACV_W) recovers it
                      // exactly. The PMACV chains are the dominant vertical
                      // wire demand of the 2048-PE grid, so the width costs
                      // routing. ifndef-guarded: a build can pass another
                      // width with -d; check the bound of the model first.
`endif
`ifdef REF_EXACT
`define A_W     25    // reference design: 8-bit A1 field (A1 = +128 aliases: the gap)
`define P_W     33
`else
`define A_W     26    // DI8MAC packed weight operand (A1<<17 | A2).
                      // Reference design: 25 (8-bit signed A1 field). 26 bits
                      // make A1 = +128 representable: with SF=1 (w2<0) the
                      // encode needs A1 = -w1, and real int8 weights/K/V
                      // matrices contain -128. Still one DSP48E2 (26x8).
`define P_W     34    // DI8MAC single-product width (26 x 8)
`endif

// ---- Weight-Loop hardware mapping (reference design, Section VI-A) ----
//   Accelerator = C columns x R WLCUs, each WLCU is a B x B PE array.
//   Deployed: C=2, R=4, B=16 -> 2048 PEs/DSPs -> 4096 MAC/cycle.
`define WL_B 16       // PE array side
//  WL_R and WL_C are ifndef-guarded: a build can change the grid size with
//  +define+WL_R=.. without editing this header. The defaults are 4 and 2.
//  CAUTION: FMW = R*BP, and the weight stream index mapping is
//  (g2 % npl)*R*BP + st2*BP + r2 -- so changing R changes the weight
//  tiling. A build with another WL_R is not functionally correct until the
//  host-side packing and the golden vectors are regenerated.
`ifndef WL_R
`define WL_R 4        // WLCUs per column
`endif
`ifndef WL_C
`define WL_C 2        // WLCU columns
`endif

// ---- ViT model shapes ----
//  Presets: +define+VIT_SMALL = ViT-S, +define+VIT_TINY = ViT-Tiny.
//  Individual overrides (take precedence): +define+VIT_TOKENS=..,
//  +define+VIT_D=.., +define+VIT_HEADS=.., +define+VIT_DFF=..
//  Note the WLCU core itself is shape-agnostic (any MatMul is tiled into
//  b x b blocks); these params size the surrounding control/buffering.
//  VIT_TINY preset (D=192, 3 heads of 64, DFF=768, 197 tokens).
`ifdef VIT_TINY
  `ifndef VIT_D
    `define VIT_D 192
  `endif
  `ifndef VIT_HEADS
    `define VIT_HEADS 3
  `endif
  `ifndef VIT_DFF
    `define VIT_DFF 768
  `endif
  `ifndef VIT_D_ATTN
    `define VIT_D_ATTN 192
  `endif
  `ifndef VIT_TOKENS
    `define VIT_TOKENS 197
  `endif
`endif
`ifdef VIT_SMALL
  `ifndef VIT_D
    `define VIT_D 384
  `endif
  `ifndef VIT_HEADS
    `define VIT_HEADS 6
  `endif
  `ifndef VIT_DFF
    `define VIT_DFF 1536
  `endif
  //  The preset also sets the attention width and the token count (the fallback values below are 768
  //  and 126).
  `ifndef VIT_D_ATTN
    `define VIT_D_ATTN 384
  `endif
  `ifndef VIT_TOKENS
    `define VIT_TOKENS 197
  `endif
`endif
//  Fallback values when no preset is defined: 126 tokens, D 1024, DFF 2048,
//  with a separate attention width VIT_D_ATTN (768) != VIT_D (1024). Head
//  dim = D_ATTN/HEADS = 64. The WLCU core is shape-agnostic; these size the
//  control and buffering.
`ifndef VIT_TOKENS
  `define VIT_TOKENS 126
`endif
`ifndef VIT_D
  `define VIT_D 1024
`endif
`ifndef VIT_D_ATTN
  `define VIT_D_ATTN 768
`endif
`ifndef VIT_HEADS
  `define VIT_HEADS 12
`endif
`ifndef VIT_DFF
  `define VIT_DFF 2048
`endif
`define VIT_LAYERS 12
//  Patch-embedding input width K = 16*16*3. ViT-B: K = D = 768. ViT-S / ViT-Tiny: K = 768 > D -> pixels
//  in region B, PE output in region A (wl_sequencer / wl_seq_route).
`ifndef VIT_PE_K
`define VIT_PE_K 768
`endif
//  Expert FFN hidden width of the MoE layers (M3ViT 384 = DFF/2). Used only for layers flagged MoE at run time
//  (CSR 0x20 mask); dense layers keep DFF.
`ifndef VIT_EH
`define VIT_EH (`VIT_DFF/2)
`endif

//  SYS_NSMX: the NSMX parameter that wl_system passes to wl_accel_core.
//  Default 8. ifndef-guarded like PMACV_W, so -d can override it.
`ifndef SYS_NSMX
`define SYS_NSMX 8
`endif


//  DSP-reduction switches. Each is independent except LN16, which needs RES16
//  or RES8: the stream-fed LN apply takes 49 cycles per token at 16 lanes
//  (1 start + 48). At RES16 (48 cycles/token) it falls ~1 cycle behind per
//  token (~197 cycles per pass) against ~600 cycles of 16-slot ring slack; the
//  host-load path (ld_ln=1) is safe only because wl_system builds one row per
//  2 AXI beats (CC_GX). A 1-row/cycle loader would overrun the ring (sim-only
//  check: "ring overrun" in wl_layernorm).
//    SMX_TABLE  softmax dc x cz product table (LUTRAM)            -64 DSP
//    LN_GFOLD   LN gamma/beta folded into the next GEMM           -64 DSP
//    LN16       LN apply at 16 lanes (2 cycles per 32-lane beat)  -32 DSP (with GFOLD)
//    RES16      residual unit at 16 lanes (RES_DIV 2)             -32 DSP
//    RES8       residual unit at  8 lanes (RES_DIV 4)             -48 DSP
//  RES_LANE_DIV is the time-multiplex factor of the residual unit (RES_DIV);
//  RES_TM is set when the unit is time-multiplexed.
`ifdef RES8
  `define RES_LANE_DIV 4
  `define RES_TM
`elsif RES16
  `define RES_LANE_DIV 2
  `define RES_TM
`else
  `define RES_LANE_DIV 1
`endif

`endif // VIT_WL_PARAMS_VH
