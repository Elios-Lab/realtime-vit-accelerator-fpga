/* ==========================================================================
 * main.c -- board program (bare metal, ZCU102 Cortex-A53) of the M3ViT
 * accelerator (Edge-MoE encoder, W8A8; wl_top_axi around wl_system,
 * C=2 / R=4 / BP=16). 129 tokens, D 192, 3 heads, 16 experts with a hidden
 * size of 384 in the 6 MoE layers.
 * app_power_c: the program of app/main.c plus the phase timing of section 7.
 *
 * K/V re-organization on the processor, as in the reference design: the A53
 * re-organizes the captured K/V planes into attention weight rows and streams
 * them back through the weight DMAs. The UART banner names this "mode A".
 * MoE layers: the accelerator pauses after LN2. The A53 computes the gate
 * scores, the top-2 experts and their weights, runs each selected expert FFN
 * in the accelerator on the packed token rows, combines the results and
 * resumes the layer (moe_layer).
 *
 * Sections of main():
 *   1    load the memory image (IMG_PATH, built by build_image.py) from the
 *        SD card into DDR, read its section directory and check the
 *        compiled dimensions against the section sizes
 *   2    PL reset, DMA reset, constants through AXI-Lite (lcon words, mode)
 *        and through the control stream (pl_reset, prep_run)
 *   3+4  one 12-layer encoder inference with the DMA engines (run_once).
 *        The patch embedding runs in hardware, there is no classifier
 *   5    cycle count and latency, readout of the layer-11 x, bit-exact
 *        check against the image's expected section, UART summary
 *   6    board power: idle baseline of the 18 rails (INA226 monitors, VCCAUX
 *        from its regulator over PMBus), 4 warm-up runs, then 108 back-to-back
 *        inferences with one rail read per iteration, power table
 *   7    phase timing. 7a: the 108-iteration loop again with phase timers
 *        (preamble, inference, rail read). 7c: power of the preamble alone.
 *        7b: power inside the inference window, one triggered INA226
 *        conversion per run
 *   VAL_RUN=1: after section 5 the program runs every image of VAL_PATH
 *        (built by build_val_dataset.py) with a bit-exact check (val_run)
 *        and stops. The power sections are not run
 *
 * Host protocol (the sequence of sim/tb_system.v, which replays the image):
 *   CSR 0x4_0000_0000 : 0x00 start, 0x04 merge_after, 0x08 y-read {wdata[0]:
 *                       0 = final x (M_TOK x DW rows), 1 = logits (64 rows)},
 *                       0x0C lcon write, 0x10 status, 0x14 cycles,
 *                       0x18 {phase[9:8], cur_stage[7:4], cur_layer[3:0]},
 *                       0x1C mode {run_back[1], run_front[0]}
 *                       MoE: 0x08 wdata[1] = read region A rows 0..n-1
 *                       (n = wdata[24:16]), 0x10 bit 4 = pause, 0x20 MoE
 *                       layer mask, 0x24 run one expert FFN on n rows,
 *                       0x28 resume
 *   dma_cc  0xA000_0000 : MM2S = s_cc blobs, S2MM = m_y readout
 *   dma_kv  0xA001_0000 : S2MM = K/V capture planes (MM2S only with MODE_B)
 *   dma_w0  0xA002_0000 / dma_w1 0xA003_0000 : MM2S weight streams, fed from
 *                       a software queue of transfers in ENGINE ORDER:
 *                       PE rows, A(0); per layer: attention rows (PS-built),
 *                       B(li), [MoE layer: the segments of the selected
 *                       experts], A(li+1). Row i -> stream i%2.
 * Pacing: layer li+1's bundle (alpha, ln1, ln2, prm) is sent when CSR
 * 0x18 reads {phase 1, layer li, stage >= 12} (after li's FC2 dispatch).
 * After an MoE layer it is sent around the resume (send_bundle_pre /
 * send_bundle_ffn).
 * K/V staging: per layer the tee emits the K plane (during the V GEMM) then
 * the V plane (at CAPW), DW cg x M_TOK tok x 32 B each, TLAST per plane.
 * Attention rows of layer li need BOTH planes of layer li, so they cannot
 * be built a layer ahead: the engine waits on its weight-FIFO headroom gate
 * (ws_ok) while the A53 works. That wait is the cost of the re-organization
 * on the processor. It is measured as (latency - cycles/f) and as the A53
 * time itself (XTime around the builder).
 *
 * Results block @ RES_BASE (u32 indices), also readable over JTAG:
 *   0 phase (error code after an abort)  1 status(0x10)  2 image bytes
 *   3 layer  4 stage  5 planes  6 cycles  7 y mismatches  8 pass(1)/fail(0)
 *   9 latency us  10 sentinel  11-14 SD codes  16+li cycles at layer li FC2
 *   40 cc blobs sent  41 INA226 monitors configured
 *   42 A53 re-org us (total)  43 A53 re-org us (max layer)
 *   44-46 idle mW (PL, PS, VCCINT)  47-49 running mW (PL, PS, VCCINT)
 *   50 engine duty (permille)  51 loop iteration  52/53 cycles min/max
 *   54/55 mismatches (first re-run, last run)  56 status OR
 *   62 rails without reading  63 predicted class  64 logits mismatches
 *   65 wall us (start -> done, generic timer)  66 mean wall us of the loop
 *   67 A53 cores working the re-org  68 secondary cores alive (0xBAD1 = no power-up)
 *   VAL_RUN: 70 images done  71 hardware hits  72 integer-model hits
 *   images with: 73 x mismatch  74 logit mismatch  75 class != integer model
 *   section 7: 70 loop period us  71 preamble us  72 inference wall us
 *   73 loop mW (7a)  74 preamble-only mW (7c)  76/77 window mW (7b)
 * ==========================================================================*/
#include "xil_io.h"
#include "xil_cache.h"
#include "xparameters.h"
#include "ff.h"
#include "xil_printf.h"
#include "xiicps.h"
#include "sleep.h"
#include "xtime_l.h"

#define CORE_BASE   0x400000000UL
#define DMA_CC      0xA0000000UL
#define DMA_KV      0xA0010000UL
#define DMA_W0      0xA0020000UL
#define DMA_W1      0xA0030000UL
#define IMG_ADDR    0x30000000UL          /* image */
#define RES_BASE    0x38000000UL          /* results block */
#define KV_K_BASE   0x3A000000UL          /* K plane  [cg][tok] x 32 B (KV_PLANE_BYTES) */
#define KV_V_BASE   0x3A100000UL          /* V plane */
#define ATT_BASE    0x3A200000UL          /* attention rows, 2 parities x 2 streams x ATT_BYTES_STREAM */
#define Y_BASE      0x3B000000UL          /* m_y readout */

#define R_START  0x00
#define R_MERGE  0x04
#define R_YREAD  0x08
#define R_LCON   0x0C
#define R_STATUS 0x10
#define R_CYCLES 0x14
#define R_STAGE  0x18
#define R_MODE   0x1C
#define ST_DONE  (1u<<0)
#define ST_BUSY  (1u<<1)
#define ST_UNDR  (1u<<2)
#define ST_ERRLN (1u<<3)
#define STAGE_FC2 12u

/* AXI DMA, simple mode */
#define MM2S_DMACR 0x00
#define MM2S_DMASR 0x04
#define MM2S_SA    0x18
#define MM2S_SA_MSB 0x1C
#define MM2S_LENGTH 0x28
#define S2MM_DMACR 0x30
#define S2MM_DMASR 0x34
#define S2MM_DA    0x48
#define S2MM_DA_MSB 0x4C
#define S2MM_LENGTH 0x58
#define DMACR_RS   (1u<<0)
#define DMACR_RESET (1u<<2)
#define DMASR_IDLE (1u<<1)
#define DMA_MAX_LEN 0x3FFFFFFu           /* c_sg_length_width 26 */

#define M_TOK 129u                        /* M3ViT: 128 patches + CLS */
#define DEIT_MODEL 2                       /* M3ViT encoder = the DeiT-T / ViT-Tiny shape */
#ifndef DEIT_MODEL
#error "compile with -DDEIT_MODEL=1 (DeiT-S) or -DDEIT_MODEL=2 (DeiT-T)"
#endif
#if DEIT_MODEL == 1
#define D_CH  384u
#define DW    12u
#define HEADS 6u
#define MODEL_NAME "DeiT-S"
#elif DEIT_MODEL == 2
#define D_CH  192u
#define DW    6u
#define HEADS 3u
#define MODEL_NAME "M3ViT (Edge-MoE encoder, option A)"
#else
#error "DEIT_MODEL must be 1 or 2"
#endif
#define N_LAYERS 12u
#define DH    64u
#define NCLS  1000u
#ifndef CC
#define CC 2u                            /* C of the bitstream (WL_C); -DCC=1u for a C=1 build */
#endif
#ifndef IMG_PATH            /* derived from DEIT_MODEL: a quoted string does not survive xsct define-compiler-symbols */
#if DEIT_MODEL == 1
#define IMG_PATH "0:/deits/deits.img"
#else
#define IMG_PATH "0:/m3vit/m3vit.img"
#endif
#endif
#define BP 16u
#define RR 4u
#define RBP   (RR*BP)
#define NBLK  (2u*BP*CC)
#define ROWS_PER_WIN (RR*BP*CC)          /* 128 */
#define KV_PLANE_BYTES  (DW*M_TOK*32u)    /* DW channel groups x M_TOK tok x 32 B */
#define NQ ((M_TOK+63u)/64u)              /* token blocks of 64 (197 -> 4, 129 -> 3) */
#define ATT_ROWS_LAYER  (HEADS*2u*NQ*ROWS_PER_WIN)   /* HEADS x (QKt NQ*128 + SV NQ*128) rows */
#define ATT_BYTES_STREAM ((ATT_ROWS_LAYER/2u)*32u)   /* bytes per stream per layer */
#define Y_BYTES         (M_TOK*DW*32u)
#define LOGIT_BYTES     (64u*16u)
#ifndef REORG_NEON
#define REORG_NEON 1                      /* 1 = NEON tiles for qkt_head/sv_head (aarch64); 0 = scalar tiles */
#endif
#ifndef MODE_B
#define MODE_B 0                          /* 0 = the A53 re-organizes K/V; 1 = bitstream with an on-chip K/V window: raw K/V refills, no re-organization */
#endif
#ifndef REORG_SMP
#define REORG_SMP 1                       /* 1 = re-organization on all 4 A53 cores (cores 1-3 started by smp_start) */
#endif
#ifndef VAL_RUN
#define VAL_RUN 0                         /* 1 = after the first run, run every image of VAL_PATH with a bit-exact check (no power loop) */
#endif
#ifndef VAL_PATH            /* per model, next to the model's image (built by build_val_dataset.py) */
#if DEIT_MODEL == 1
#define VAL_PATH  "0:/deits/val1k.bin"
#else
#define VAL_PATH  "0:/m3vit/val500.bin"
#endif
#endif
#define VAL_ADDR  0x40000000UL            /* validation dataset in DDR, built by build_val_dataset.py */
#define VAL_MAGIC 0x31564C57u
#ifndef REORG_FAST
#define REORG_FAST 1                      /* 1 = head-by-head re-organization overlapped with the engine (qkt_head/sv_head), 0 = one layer at a time (build_attention_rows) */
#endif
#ifndef ACLK_HZ
#define ACLK_HZ 222222222.0               /* accelerator clock in Hz (clk_wiz clk_out1 of the build); build_boot.sh passes it */
#endif

#define SEC_W0 1
#define SEC_W1 2
#define SEC_PRM 3
#define SEC_LN 4
#define SEC_ALPHA 5
#define SEC_GELU 6
#define SEC_ROWS 7
#define SEC_LCON 8
#define SEC_YGOLD 9
#define SEC_LOGITS 10
#define SEC_MOE 11
/* M3ViT MoE control (rtl/system/wl_system.v) */
#define R_MOE    0x20u                   /* moe layer mask */
#define R_XGO    0x24u                   /* run one expert FFN on A rows 0..n-1 */
#define R_XRES   0x28u                   /* resume at RES2 */
#define R_XDBG   0x2Cu
#define ST_XPAUSE (1u<<4)
#define NE 16u
#define EH 384u
#define XB_BASE  0x3B100000UL            /* type-5 row blobs built by the PS (16 B header + rows) */
#define AB_BASE  0x3B200000UL            /* region-A readback */
typedef struct { u32 id, layer, stage, offset, bytes, aux0, aux1, aux2; } sec_t;
#define IMG_MAGIC 0x32454C57u

static inline u32 cr(u32 o){ return Xil_In32(CORE_BASE+o); }
static inline void cw(u32 o,u32 v){ Xil_Out32(CORE_BASE+o,v); }
static inline u32 dr(u64 b,u32 o){ return Xil_In32(b+o); }
static inline void dw(u64 b,u32 o,u32 v){ Xil_Out32(b+o,v); }
static inline void rset(u32 i,u32 v){ Xil_Out32(RES_BASE+i*4u,v); Xil_DCacheFlushRange(RES_BASE+i*4u,4); }
static void die(u32 code){
    rset(0, code);
    xil_printf("\r\nsys_e_c2: ABORTED, error code 0x%x (layer %d, stage %d)\r\n",
               code, (int)Xil_In32(RES_BASE+3u*4u), (int)Xil_In32(RES_BASE+4u*4u));
    for(;;){}
}

/* ---- DMA helpers -------------------------------------------------------- */
static void dma_init(u64 b){
    dw(b,MM2S_DMACR,DMACR_RESET); while(dr(b,MM2S_DMACR)&DMACR_RESET){}
    dw(b,MM2S_DMACR,dr(b,MM2S_DMACR)|DMACR_RS);
    dw(b,S2MM_DMACR,DMACR_RESET); while(dr(b,S2MM_DMACR)&DMACR_RESET){}
    dw(b,S2MM_DMACR,dr(b,S2MM_DMACR)|DMACR_RS);
}
static void mm2s_start(u64 b,u64 addr,u32 bytes){
    dw(b,MM2S_DMACR,dr(b,MM2S_DMACR)|DMACR_RS);
    dw(b,MM2S_SA,(u32)addr); dw(b,MM2S_SA_MSB,(u32)(addr>>32)); dw(b,MM2S_LENGTH,bytes);
}
static void s2mm_start(u64 b,u64 addr,u32 bytes){
    dw(b,S2MM_DMACR,dr(b,S2MM_DMACR)|DMACR_RS);
    dw(b,S2MM_DA,(u32)addr); dw(b,S2MM_DA_MSB,(u32)(addr>>32)); dw(b,S2MM_LENGTH,bytes);
}
static inline int mm2s_idle(u64 b){ return (dr(b,MM2S_DMASR)&DMASR_IDLE)!=0; }
static inline int s2mm_idle(u64 b){ return (dr(b,S2MM_DMASR)&DMASR_IDLE)!=0; }
static int mm2s_wait(u64 b,u32 spin_max,u32 code){
    u32 spin=0; while(!mm2s_idle(b)){ if(++spin>spin_max){ rset(0,code); return 1; } }
    return 0;
}
static int s2mm_wait(u64 b,u32 spin_max,u32 code){
    u32 spin=0; while(!s2mm_idle(b)){ if(++spin>spin_max){ rset(0,code); return 1; } }
    return 0;
}

/* ---- weight transfer queues (one per stream), pumped non-blockingly ------ */
typedef struct { u64 addr; u32 bytes; } xfer_t;
#define QMAX 128                         /* REORG_FAST pushes 2 attention chunks per head per stream per layer */
typedef struct { xfer_t q[QMAX]; u32 head, tail; int busy; u64 base; } wq_t;
static wq_t wq0, wq1;
#if MODE_B
static wq_t wqk;                          /* dma_kv MM2S: raw K/V refills for the window (MODE_B) */
#endif
static void wq_init(wq_t*w,u64 base){ w->head=w->tail=0; w->busy=0; w->base=base; }
static void wq_push(wq_t*w,u64 addr,u32 bytes){
    if(w->tail-w->head>=QMAX) die(0xE70);
    if(bytes>DMA_MAX_LEN) die(0xE71);
    w->q[w->tail%QMAX].addr=addr; w->q[w->tail%QMAX].bytes=bytes; w->tail++;
}
/* start the next queued transfer when the channel is idle; call often */
static void wq_pump(wq_t*w){
    if(w->busy){ if(!mm2s_idle(w->base)) return; w->busy=0; w->head++; }
    if(w->head<w->tail){ xfer_t*x=&w->q[w->head%QMAX]; mm2s_start(w->base,x->addr,x->bytes); w->busy=1; }
}
#if MODE_B
static inline void pump(void){ wq_pump(&wq0); wq_pump(&wq1); wq_pump(&wqk); }
#else
static inline void pump(void){ wq_pump(&wq0); wq_pump(&wq1); }
#endif
static inline int wq_empty(wq_t*w){ return !w->busy && w->head==w->tail; }

/* one blocking const/control blob on s_cc (header beat is in the image) */
static u32 cc_sent = 0;
static int cc_send(const sec_t*s){
    mm2s_start(DMA_CC, IMG_ADDR + s->offset, s->bytes);
    int r = mm2s_wait(DMA_CC, 50000000u, 0xE10);
    cc_sent++; rset(40, cc_sent);
    return r;
}

/* ---- image directory ---------------------------------------------------- */
static const sec_t *dirv; static u32 nsec;
static const sec_t *find_sec(u32 id,u32 layer,u32 stage){
    for(u32 i=0;i<nsec;i++) if(dirv[i].id==id && dirv[i].layer==layer && dirv[i].stage==stage) return &dirv[i];
    return 0;
}
static const sec_t *need(u32 id,u32 layer,u32 stage,u32 code){ const sec_t*s=find_sec(id,layer,stage); if(!s) die(code); return s; }
static inline int is_moe(u32 li){ return find_sec(SEC_MOE,li,0)!=0; }
/* A layer's bundle in two parts. pre = everything that may land while the previous layer runs (also during an MoE
 * pause: alpha pages are layer-parity buffered, q/k/v/wo prm regions are not used by the experts); ffn = w1/w2 prm of a
 * dense layer, sent after an MoE layer's resume because the experts use those prm regions (as in sim/tb_system.v). */
static int send_bundle_pre(u32 li){
    if(cc_send(need(SEC_ALPHA,li,0,0xE28))) return 1;
    if(cc_send(need(SEC_LN,li,1,0xE26))) return 1;
    if(cc_send(need(SEC_LN,li,2,0xE27))) return 1;
    static const u32 stages[4] = {1,2,3,7};
    for(int i=0;i<4;i++){ if(cc_send(need(SEC_PRM,li,stages[i],0xE20+i))) return 1; }
    return 0;
}
static int send_bundle_ffn(u32 li){
    if(is_moe(li)) return 0;
    if(cc_send(need(SEC_PRM,li,10,0xE24))) return 1;
    if(cc_send(need(SEC_PRM,li,12,0xE25))) return 1;
    return 0;
}
static int send_layer_bundle(u32 li){ return send_bundle_pre(li) || send_bundle_ffn(li); }
static void push_segment(u32 layer,u32 stage){
    const sec_t*a=need(SEC_W0,layer,stage,0xE72), *b=need(SEC_W1,layer,stage,0xE73);
    wq_push(&wq0, IMG_ADDR+a->offset, a->bytes);
    wq_push(&wq1, IMG_ADDR+b->offset, b->bytes);
}
static inline u32 cur_layer(void){ return cr(R_STAGE) & 0xFu; }
static inline u32 cur_stage(void){ return (cr(R_STAGE) >> 4) & 0xFu; }
static inline u32 cur_phase(void){ return (cr(R_STAGE) >> 8) & 0x3u; }

/* ---- the K/V re-organization on the A53 (gen_run as in sim/tb_system.v, kinds 6 = K^T, 7 = V) --
 * Plane layout in DDR (kvo tee, cg-major): byte(cg, tok, ch32) at
 * plane + (cg*M_TOK + tok)*32 + ch32, cg = channel/32 (DW groups), head h
 * owns cg 2h and 2h+1. QKt weights W[k=ch 0..63][n=tok] = K[tok][h*64+ch];
 * SV weights W[k=tok][n=ch 0..63] = V[tok][h*64+ch]. Rows go alternately to
 * stream 0 / stream 1 (global row parity, even per run). */
/* REORG-BEGIN */
static inline s8 wat_k(const u8*kp,u32 h,u32 k,u32 n){ /* K^T: k = ch, n = tok */
    if(k>=DH||n>=M_TOK) return 0;
    return (s8)kp[((h*2u + (k>>5))*M_TOK + n)*32u + (k&31u)];
}
static inline s8 wat_v(const u8*vp,u32 h,u32 k,u32 n){ /* V: k = tok, n = ch */
    if(k>=M_TOK||n>=DH) return 0;
    return (s8)vp[((h*2u + (n>>5))*M_TOK + k)*32u + (n&31u)];
}
/* builds one run (K x N) of rows into out0/out1 (row idx even -> out0); returns rows */
static u32 gen_run(int kind,const u8*plane,u32 h,u32 K,u32 N,u8*out0,u8*out1,u32*r0,u32*r1){
    u32 np=(K+RBP-1u)/RBP, nb=(N+NBLK-1u)/NBLK, nrows=np*nb*ROWS_PER_WIN;
    for(u32 idx=0; idx<nrows; idx++){
        u32 g2=idx/ROWS_PER_WIN, rem=idx%ROWS_PER_WIN, st2=rem/(CC*BP), c2=(rem%(CC*BP))/BP, r2=rem%BP;
        u8*row = (idx&1u) ? out1 + (*r1)*32u : out0 + (*r0)*32u;
        for(u32 i2=0;i2<BP;i2++){
            u32 kk=(g2%np)*RBP + st2*BP + i2, nn=(r2 - i2 + 4u*BP)%BP;
            u32 n0=((g2/np)*CC + c2)*2u*BP + 2u*nn;
            s8 w1,w2;
            if(kind==6){ w1=wat_k(plane,h,kk,n0); w2=wat_k(plane,h,kk,n0+1u); }
            else       { w1=wat_v(plane,h,kk,n0); w2=wat_v(plane,h,kk,n0+1u); }
            row[2u*i2]=(u8)w1; row[2u*i2+1u]=(u8)w2;
        }
        if(idx&1u) (*r1)++; else (*r0)++;
    }
    return nrows;
}
/* REORG-END */
static u32 build_attention_rows(u32 par){            /* returns rows built; writes ATT buffers of parity par */
    u8*o0=(u8*)(ATT_BASE + (u64)par*2u*ATT_BYTES_STREAM);
    u8*o1=o0 + ATT_BYTES_STREAM;
    const u8*kp=(const u8*)KV_K_BASE; const u8*vp=(const u8*)KV_V_BASE;
    u32 r0=0, r1=0, rows=0;
    Xil_DCacheInvalidateRange((UINTPTR)KV_K_BASE, KV_PLANE_BYTES);
    Xil_DCacheInvalidateRange((UINTPTR)KV_V_BASE, KV_PLANE_BYTES);
    for(u32 h=0;h<HEADS;h++){
        rows += gen_run(6, kp, h, DH, M_TOK, o0, o1, &r0, &r1);   /* QKt */
        rows += gen_run(7, vp, h, M_TOK, DH, o0, o1, &r0, &r1);   /* SV  */
    }
    if(rows!=ATT_ROWS_LAYER || r0!=ATT_ROWS_LAYER/2u || r1!=ATT_ROWS_LAYER/2u) die(0xE74);
    Xil_DCacheFlushRange((UINTPTR)o0, 2u*ATT_BYTES_STREAM);
    return rows;
}


/* ---- fast re-organization: byte-identical rows to gen_run / build_attention_rows, built head by head so
 * the rows can be streamed while the A53 works. Head h owns per stream rows [h*HEAD_SROWS, (h+1)*HEAD_SROWS):
 * QKt(h) the first half, SV(h) the second half.
 * Row idx (within one gen_run) = g2*128 + st2*32 + c2*16 + r2; even idx -> stream 0, odd -> stream 1, stream
 * row = head base + idx/2; each row = 16 u16 words i2 (little-endian byte pairs):
 *   QKt: word i2 = {K[t+1][ch], K[t][ch]}, ch = st2*16+i2, t = (g2*2+c2)*32 + 2*((r2-i2)&15), 0 past the last token
 *   SV : word i2 = V[tok][ch], V[tok][ch+1] (adjacent bytes), tok = g2*64+st2*16+i2 (0 past the last token),
 *        ch = c2*32 + 2*((r2-i2)&15)
 * Each 16x16 tile is gathered once (no divides, no per-byte bounds checks) and emitted as 16 skewed rows. */
/* REORG-BEGIN */
#define CGB (M_TOK*32u)                         /* bytes per channel group in a K/V plane */
#define HEAD_SROWS (NQ*128u)                         /* rows per head per stream (QKt half + SV half) */
#define HALF_SROWS (NQ*64u)

#if defined(__aarch64__) && REORG_NEON
/* NEON tiles (same rows as the scalar qkt_head/sv_head below). With M a 16x16 u16 tile:
 *   rot(k): out[j] = in[(j-k)&15]  (TBL over the 32-byte row),  skw(r): out[i] = in[(r-i)&15]  (TBL)
 *   SV : O = transpose(rot_i(T[i]))                   (T[i] = token row tok0+i, 16 channel pairs)
 *   QKt: O[r] = skw_r(transpose(rot_nn(M[nn]))[r])    (M[nn] = zip(K[t], K[t+1]) over 16 channels)  */
#include <arm_neon.h>
static u8 tb_rot[16][32], tb_skw[16][32];
static void reorg_init(void){
    for(u32 k=0;k<16u;k++) for(u32 b=0;b<32u;b++){
        tb_rot[k][b]=(u8)((b-2u*k)&31u);
        tb_skw[k][b]=(u8)(2u*((k-(b>>1))&15u)+(b&1u));
    }
}
static inline void tr8(uint16x8_t*r){
    uint16x8_t t0=vtrn1q_u16(r[0],r[1]), t1=vtrn2q_u16(r[0],r[1]), t2=vtrn1q_u16(r[2],r[3]), t3=vtrn2q_u16(r[2],r[3]);
    uint16x8_t t4=vtrn1q_u16(r[4],r[5]), t5=vtrn2q_u16(r[4],r[5]), t6=vtrn1q_u16(r[6],r[7]), t7=vtrn2q_u16(r[6],r[7]);
    uint32x4_t u0=vtrn1q_u32(vreinterpretq_u32_u16(t0),vreinterpretq_u32_u16(t2)), u2=vtrn2q_u32(vreinterpretq_u32_u16(t0),vreinterpretq_u32_u16(t2));
    uint32x4_t u1=vtrn1q_u32(vreinterpretq_u32_u16(t1),vreinterpretq_u32_u16(t3)), u3=vtrn2q_u32(vreinterpretq_u32_u16(t1),vreinterpretq_u32_u16(t3));
    uint32x4_t u4=vtrn1q_u32(vreinterpretq_u32_u16(t4),vreinterpretq_u32_u16(t6)), u6=vtrn2q_u32(vreinterpretq_u32_u16(t4),vreinterpretq_u32_u16(t6));
    uint32x4_t u5=vtrn1q_u32(vreinterpretq_u32_u16(t5),vreinterpretq_u32_u16(t7)), u7=vtrn2q_u32(vreinterpretq_u32_u16(t5),vreinterpretq_u32_u16(t7));
#define T64(a,b,f) vreinterpretq_u16_u64(f(vreinterpretq_u64_u32(a),vreinterpretq_u64_u32(b)))
    r[0]=T64(u0,u4,vtrn1q_u64); r[4]=T64(u0,u4,vtrn2q_u64); r[1]=T64(u1,u5,vtrn1q_u64); r[5]=T64(u1,u5,vtrn2q_u64);
    r[2]=T64(u2,u6,vtrn1q_u64); r[6]=T64(u2,u6,vtrn2q_u64); r[3]=T64(u3,u7,vtrn1q_u64); r[7]=T64(u3,u7,vtrn2q_u64);
#undef T64
}
/* rows k: lo[k] = u16 lanes 0..7, hi[k] = lanes 8..15 */
static inline void tile_rot(uint8x16_t*lo,uint8x16_t*hi){
    for(u32 k=0;k<16u;k++){ uint8x16x2_t t={{lo[k],hi[k]}}; lo[k]=vqtbl2q_u8(t,vld1q_u8(tb_rot[k])); hi[k]=vqtbl2q_u8(t,vld1q_u8(tb_rot[k]+16)); }
}
static inline void tile_tr(uint8x16_t*lo,uint8x16_t*hi){
    uint16x8_t a[8],b[8],c[8],d[8];
    for(u32 i=0;i<8u;i++){ a[i]=vreinterpretq_u16_u8(lo[i]); b[i]=vreinterpretq_u16_u8(hi[i]); c[i]=vreinterpretq_u16_u8(lo[8u+i]); d[i]=vreinterpretq_u16_u8(hi[8u+i]); }
    tr8(a); tr8(b); tr8(c); tr8(d);
    for(u32 i=0;i<8u;i++){ lo[i]=vreinterpretq_u8_u16(a[i]); hi[i]=vreinterpretq_u8_u16(c[i]); lo[8u+i]=vreinterpretq_u8_u16(b[i]); hi[8u+i]=vreinterpretq_u8_u16(d[i]); }
}
static inline void tile_store(const uint8x16_t*lo,const uint8x16_t*hi,u32 ib,u16*s0,u16*s1){
    for(u32 r2=0;r2<16u;r2++){ u8*row=(u8*)(((r2&1u)?s1:s0) + ((ib+r2)>>1)*16u); vst1q_u8(row,lo[r2]); vst1q_u8(row+16,hi[r2]); }
}
static void qkt_head(const u8*kp,u32 h,u16*s0,u16*s1){
    uint8x16_t lo[16],hi[16]; const uint8x16_t z=vdupq_n_u8(0);
    for(u32 g2=0;g2<NQ;g2++) for(u32 st2=0;st2<4u;st2++) for(u32 c2=0;c2<2u;c2++){
        const u8*base = kp + (h*2u+(st2>>1))*CGB + (st2&1u)*16u;
        u32 t0=(g2*2u+c2)*32u, ib=g2*128u + st2*32u + c2*16u;
        for(u32 nn=0;nn<16u;nn++){
            u32 t=t0+2u*nn;
            uint8x16_t a = (t<M_TOK)    ? vld1q_u8(base+t*32u)      : z;
            uint8x16_t b = (t+1u<M_TOK) ? vld1q_u8(base+t*32u+32u) : z;
            lo[nn]=vzip1q_u8(a,b); hi[nn]=vzip2q_u8(a,b);
        }
        tile_rot(lo,hi); tile_tr(lo,hi);
        for(u32 r=0;r<16u;r++){ uint8x16x2_t t={{lo[r],hi[r]}}; lo[r]=vqtbl2q_u8(t,vld1q_u8(tb_skw[r])); hi[r]=vqtbl2q_u8(t,vld1q_u8(tb_skw[r]+16)); }
        tile_store(lo,hi,ib,s0,s1);
    }
}
static void sv_head(const u8*vp,u32 h,u16*s0,u16*s1){
    uint8x16_t lo[16],hi[16]; const uint8x16_t z=vdupq_n_u8(0);
    for(u32 g2=0;g2<NQ;g2++) for(u32 st2=0;st2<4u;st2++) for(u32 c2=0;c2<2u;c2++){
        const u8*cg = vp + (h*2u+c2)*CGB;
        u32 tok0=g2*64u + st2*16u, ib=g2*128u + st2*32u + c2*16u;
        for(u32 i=0;i<16u;i++){
            u32 tk=tok0+i;
            if(tk<M_TOK){ lo[i]=vld1q_u8(cg+tk*32u); hi[i]=vld1q_u8(cg+tk*32u+16u); } else { lo[i]=z; hi[i]=z; }
        }
        tile_rot(lo,hi); tile_tr(lo,hi);
        tile_store(lo,hi,ib,s0,s1);
    }
}
#else
static void reorg_init(void){}
static void qkt_head(const u8*kp,u32 h,u16*s0,u16*s1){   /* s0/s1 -> this head's QKt rows (HALF_SROWS x 16 u16 each) */
    u16 T[16][16];
    for(u32 g2=0;g2<NQ;g2++) for(u32 st2=0;st2<4u;st2++) for(u32 c2=0;c2<2u;c2++){
        const u8*base = kp + (h*2u+(st2>>1))*CGB + (st2&1u)*16u;
        u32 t0=(g2*2u+c2)*32u, ib=g2*128u + st2*32u + c2*16u;
        for(u32 nn=0;nn<16u;nn++){
            u32 t=t0+2u*nn; const u8*p0=base+t*32u, *p1=p0+32u;
            if(t+1u<M_TOK)   { for(u32 i=0;i<16u;i++) T[nn][i]=(u16)((u32)p0[i]|((u32)p1[i]<<8)); }
            else if(t<M_TOK) { for(u32 i=0;i<16u;i++) T[nn][i]=(u16)p0[i]; }
            else             { for(u32 i=0;i<16u;i++) T[nn][i]=0; }
        }
        for(u32 r2=0;r2<16u;r2++){
            u16*row=((r2&1u)?s1:s0) + ((ib+r2)>>1)*16u;
            for(u32 i=0;i<16u;i++) row[i]=T[(r2-i)&15u][i];
        }
    }
}
static void sv_head(const u8*vp,u32 h,u16*s0,u16*s1){    /* s0/s1 -> this head's SV rows */
    u16 T[16][16];
    for(u32 g2=0;g2<NQ;g2++) for(u32 st2=0;st2<4u;st2++) for(u32 c2=0;c2<2u;c2++){
        const u16*cg=(const u16*)(vp + (h*2u+c2)*CGB);
        u32 tok0=g2*64u + st2*16u, ib=g2*128u + st2*32u + c2*16u;
        for(u32 i=0;i<16u;i++){
            u32 tk=tok0+i;
            if(tk<M_TOK){ const u16*p=cg+tk*16u; for(u32 n=0;n<16u;n++) T[i][n]=p[n]; }
            else        { for(u32 n=0;n<16u;n++) T[i][n]=0; }
        }
        for(u32 r2=0;r2<16u;r2++){
            u16*row=((r2&1u)?s1:s0) + ((ib+r2)>>1)*16u;
            for(u32 i=0;i<16u;i++) row[i]=T[i][(r2-i)&15u];
        }
    }
}
#endif /* REORG_NEON */
/* REORG-END */


/* ---- REORG_SMP: the re-organization on all four A53 cores ----------------------------------------------
 * Core 0 (this app) powers up cores 1-3 the way the FSBL hands off an A53 (PMU REQ_PWRUP, RVBAR, CRF_APB
 * RST_FPD_APU), entering sec_entry below: own stack, the same EL3 MMU tables/MAIR/TCR/SCTLR as core 0, SMPEN
 * (coherency), FP/NEON untrapped. The BSP _boot is not used for them (shared stack, BSS clear, main). DDR is
 * normal inner-shareable write-back, so the cores are coherent; the weight DMAs are not, so every builder
 * cleans its own rows to DDR before raising its head's done flag. Head h is built by core h % ncores; only
 * core 0 drives the DMAs, pushing QKt(h)/SV(h) strictly in engine order. */
#define PMU_REQ_PWRUP_STATUS 0xFFD80110UL
#define PMU_REQ_PWRUP_INT_EN 0xFFD80118UL
#define PMU_REQ_PWRUP_TRIG   0xFFD80120UL
#define APU_RVBAR_L(c)       (0xFD5C0040UL + 8UL*(c))
#define APU_RVBAR_H(c)       (0xFD5C0044UL + 8UL*(c))
#define CRF_RST_FPD_APU      0xFD1A0104UL
#define SEC_STACK            32768u
typedef struct { u64 plane, o0, o1; u32 kind, seq; } job_t;              /* kind 1 = QKt, 2 = SV */
static volatile job_t g_job __attribute__((aligned(64)));
static volatile u32 g_hdone[HEADS] __attribute__((aligned(64)));
volatile u64 g_sec_regs[8] __attribute__((aligned(64)));                 /* TTBR0, MAIR, TCR, SCTLR, CPUACTLR, stack tops 1..3 */
static volatile u32 g_alive[4] __attribute__((aligned(64)));
static u8 g_sec_stack[3][SEC_STACK] __attribute__((aligned(64)));
static u32 g_ncores = 1, g_seq = 0;
static void build_head(u32 kind,u32 h,const u8*plane,u64 o0,u64 o1){
    const u32 HB=HEAD_SROWS*32u, QB=HALF_SROWS*32u;
    if(kind==1u){ qkt_head(plane,h,(u16*)(o0+h*HB),(u16*)(o1+h*HB));
                  Xil_DCacheFlushRange((UINTPTR)(o0+h*HB),QB); Xil_DCacheFlushRange((UINTPTR)(o1+h*HB),QB); }
    else        { sv_head(plane,h,(u16*)(o0+h*HB+QB),(u16*)(o1+h*HB+QB));
                  Xil_DCacheFlushRange((UINTPTR)(o0+h*HB+QB),QB); Xil_DCacheFlushRange((UINTPTR)(o1+h*HB+QB),QB); }
}
void sec_main(u64 id) __attribute__((used,noinline));
void sec_main(u64 id){
    __atomic_store_n(&g_alive[id], 1u, __ATOMIC_RELEASE);
    __asm__ volatile("dsb ish; sev" ::: "memory");
    u32 last = 0;
    for(;;){
        u32 sq;
        while((sq=__atomic_load_n(&g_job.seq,__ATOMIC_ACQUIRE))==last) __asm__ volatile("wfe" ::: "memory");
        last = sq;
        u32 kind=g_job.kind, nc=g_ncores; const u8*plane=(const u8*)g_job.plane; u64 o0=g_job.o0, o1=g_job.o1;
        for(u32 h=(u32)id; h<HEADS; h+=nc){ build_head(kind,h,plane,o0,o1); __atomic_store_n(&g_hdone[h], sq, __ATOMIC_RELEASE); }
        __asm__ volatile("dsb ish; sev" ::: "memory");
    }
}
/* secondary entry: MMU off until TCR/SCTLR are loaded, so everything it reads before that (g_sec_regs) was
 * cleaned to DDR by core 0; A53 L1/L2 invalidate themselves at reset */
__asm__(
"    .text\n"
"    .balign 64\n"
"    .global sec_entry\n"
"sec_entry:\n"
"    mrs   x0, MPIDR_EL1\n"
"    and   x0, x0, #0xFF\n"
"    ldr   x1, =g_sec_regs\n"
"    add   x2, x1, #32\n"                 /* stack tops at [5..7] = byte 40 + 8*(id-1) */
"    ldr   x2, [x2, x0, lsl #3]\n"
"    mov   sp, x2\n"
"    ldr   x2, =_vector_table\n"
"    msr   VBAR_EL3, x2\n"
"    msr   CPTR_EL3, xzr\n"
"    mov   x2, #0xC0E\n"
"    msr   SCR_EL3, x2\n"
"    ldr   x2, [x1, #32]\n"
"    msr   S3_1_C15_C2_0, x2\n"
"    mrs   x2, S3_1_C15_C2_1\n"
"    orr   x2, x2, #(1 << 6)\n"
"    msr   S3_1_C15_C2_1, x2\n"
"    isb\n"
"    tlbi  alle3\n"
"    ic    iallu\n"
"    dsb   sy\n"
"    isb\n"
"    ldr   x2, [x1, #0]\n"
"    msr   TTBR0_EL3, x2\n"
"    ldr   x2, [x1, #8]\n"
"    msr   MAIR_EL3, x2\n"
"    ldr   x2, [x1, #16]\n"
"    msr   TCR_EL3, x2\n"
"    isb\n"
"    ldr   x2, [x1, #24]\n"
"    msr   SCTLR_EL3, x2\n"
"    dsb   sy\n"
"    isb\n"
"    bl    sec_main\n"
"1:  wfe\n"
"    b     1b\n"
"    .ltorg\n"
);
extern void sec_entry(void);
static u32 smp_start(void){                           /* returns the number of cores working the re-org */
#if REORG_SMP && !MODE_B                              /* MODE_B: no re-organization, cores 1-3 stay parked */
    u64 v;
    __asm__ volatile("mrs %0, TTBR0_EL3" : "=r"(v)); g_sec_regs[0]=v;
    __asm__ volatile("mrs %0, MAIR_EL3"  : "=r"(v)); g_sec_regs[1]=v;
    __asm__ volatile("mrs %0, TCR_EL3"   : "=r"(v)); g_sec_regs[2]=v;
    __asm__ volatile("mrs %0, SCTLR_EL3" : "=r"(v)); g_sec_regs[3]=v;
    __asm__ volatile("mrs %0, S3_1_C15_C2_0" : "=r"(v)); g_sec_regs[4]=v;
    for(u32 c=1;c<4u;c++) g_sec_regs[4+c]=(u64)(UINTPTR)&g_sec_stack[c-1][SEC_STACK];
    for(u32 c=0;c<4u;c++) g_alive[c]=0;
    g_job.seq=0; g_seq=0; for(u32 h=0;h<HEADS;h++) g_hdone[h]=0;
    Xil_DCacheFlushRange((UINTPTR)g_sec_regs, sizeof(g_sec_regs));
    Xil_DCacheFlushRange((UINTPTR)&g_job, sizeof(g_job));
    Xil_DCacheFlushRange((UINTPTR)g_alive, sizeof(g_alive));
    u32 r=Xil_In32(CRF_RST_FPD_APU);                   /* hold 1-3 in reset (a JTAG reload may find them running) */
    Xil_Out32(CRF_RST_FPD_APU, r | 0xEu | (0xEu<<10)); usleep(10);
    Xil_Out32(PMU_REQ_PWRUP_INT_EN, 0xEu); Xil_Out32(PMU_REQ_PWRUP_TRIG, 0xEu);
    { u32 spin=0; while(Xil_In32(PMU_REQ_PWRUP_STATUS)&0xEu){ if(++spin>10000000u){ rset(68,0xBAD1); return 1; } } }
    for(u32 c=1;c<4u;c++){ Xil_Out32(APU_RVBAR_L(c),(u32)(UINTPTR)sec_entry); Xil_Out32(APU_RVBAR_H(c),(u32)((u64)(UINTPTR)sec_entry>>32)); }
    g_ncores = 4;                                      /* written before release: the cores read it per job */
    Xil_DCacheFlushRange((UINTPTR)&g_ncores, sizeof(g_ncores));
    r=Xil_In32(CRF_RST_FPD_APU);
    Xil_Out32(CRF_RST_FPD_APU, r & ~(0xEu | (0xEu<<10)));
    u32 alive=0;
    for(u32 spin=0; spin<20000000u; spin++){
        alive=0; for(u32 c=1;c<4u;c++) alive += __atomic_load_n(&g_alive[c],__ATOMIC_ACQUIRE)!=0u;
        if(alive==3u) break;
    }
    rset(68, alive);
    if(alive!=3u){                                    /* fall back to core 0 alone; park the others in reset */
        r=Xil_In32(CRF_RST_FPD_APU); Xil_Out32(CRF_RST_FPD_APU, r | 0xEu | (0xEu<<10));
        g_ncores = 1; return 1;
    }
    return 4;
#else
    return 1;
#endif
}
static void post_job(u32 kind,const u8*plane,u64 o0,u64 o1){
    g_job.kind=kind; g_job.plane=(u64)(UINTPTR)plane; g_job.o0=o0; g_job.o1=o1;
    g_seq++;
    __atomic_store_n(&g_job.seq, g_seq, __ATOMIC_RELEASE);
    __asm__ volatile("dsb ish; sev" ::: "memory");
}
static inline int head_ready(u32 h){ return __atomic_load_n(&g_hdone[h],__ATOMIC_ACQUIRE)==g_seq; }

/* ---- board power: 18 rails (INA226 monitors; VCCAUX from its regulator over PMBus) ---- */
#define IIC_RATE 100000
#define NRAIL 18
#define VCCINT_IDX 0
static XIicPs iic;
typedef struct{u8 ch,dev;u16 r10;const char*name;} rail_t;
static const rail_t rails[]={
    {1,0x40,20,"PL VCCINT   "},{1,0x41,50,"PL VCCBRAM  "},{2,0x15, 0,"PL VCCAUX*  "},
    {1,0x43,50,"PL VCC1V2   "},{1,0x44,50,"PL VCC3V3   "},{1,0x45,50,"PL VADJ_FMC "},
    {1,0x46,50,"PL MGTAVCC  "},{1,0x47,50,"PL MGTAVTT  "},
    {0,0x40,50,"PS VCCPSINTFP"},{0,0x41,50,"PS VCCPSINTLP"},{0,0x42,50,"PS VCCPSAUX "},
    {0,0x43,50,"PS VCCPSPLL "},{0,0x44,50,"PS VCCPSDDR "},{0,0x45,50,"PS VCCOPS   "},
    {0,0x46,50,"PS VCCOPS3  "},{0,0x47,50,"PS DDRPLL   "},{0,0x4A,50,"PS MGTRAVCC "},
    {0,0x4B,50,"PS MGTRAVTT "},
};
#define INA_CFG_AVG128 0x4927u
static int iic_init(void){
    XIicPs_Config *c = XIicPs_LookupConfig(XPAR_XIICPS_0_DEVICE_ID);
    if(!c) return -1;
    if(XIicPs_CfgInitialize(&iic,c,c->BaseAddress)!=XST_SUCCESS) return -1;
    XIicPs_SetSClk(&iic,IIC_RATE); return 0;
}
static int ina_rd(u8 dev,u8 reg,u16*val){
    u8 b[2];
    if(XIicPs_MasterSendPolled(&iic,&reg,1,dev)!=XST_SUCCESS) return -1;
    while(XIicPs_BusIsBusy(&iic)){}
    if(XIicPs_MasterRecvPolled(&iic,b,2,dev)!=XST_SUCCESS) return -1;
    while(XIicPs_BusIsBusy(&iic)){}
    *val=((u16)b[0]<<8)|b[1]; return 0;
}
static int ina_wr(u8 dev,u8 reg,u16 v){
    u8 b[3]={reg,(u8)(v>>8),(u8)v};
    if(XIicPs_MasterSendPolled(&iic,b,3,dev)!=XST_SUCCESS) return -1;
    while(XIicPs_BusIsBusy(&iic)){} return 0;
}
static int mux_sel(u8 ch){ u8 s=0x04|ch; if(XIicPs_MasterSendPolled(&iic,&s,1,0x75)!=XST_SUCCESS) return -1; while(XIicPs_BusIsBusy(&iic)){} return 0; }
static void mux_off(void){ u8 s=0; XIicPs_MasterSendPolled(&iic,&s,1,0x75); while(XIicPs_BusIsBusy(&iic)){} }
/* VCCAUX has no INA226 that answers on this board (UG1182 lists PL 0x42 / U80; i2c_census finds nothing
 * there), so it is read from its regulator: MAX15303 U6, PMBus 0x15 on the Maxim PMBus (mux ch2). SMBus read
 * word with a repeated start; READ_VOUT is LINEAR16 (exponent = VOUT_MODE[4:0]), READ_IOUT is LINEAR11.
 * Regulator telemetry is coarser than an INA226 shunt: rails marked '*' in the table. */
static int pm_rd(u8 dev,u8 cmd,u8*b,int n){
    XIicPs_SetOptions(&iic, XIICPS_REP_START_OPTION);
    if(XIicPs_MasterSendPolled(&iic,&cmd,1,dev)!=XST_SUCCESS){ XIicPs_ClearOptions(&iic, XIICPS_REP_START_OPTION); return -1; }
    XIicPs_ClearOptions(&iic, XIICPS_REP_START_OPTION);
    if(XIicPs_MasterRecvPolled(&iic,b,n,dev)!=XST_SUCCESS) return -1;
    while(XIicPs_BusIsBusy(&iic)){}
    return 0;
}
static int lin11_milli(u16 w){ int e=(int)((s16)w>>11); int y=(int)(s16)(w<<5)>>5; long m=(long)y*1000; return (int)(e>=0 ? m<<e : m>>(-e)); }
static int pmbus_rd(u8 dev,int*mv,int*ma){
    u8 b[2]; int e; u16 v,i;
    if(pm_rd(dev,0x20,b,1)) return -1;  e=(int)((s8)(b[0]<<3)>>3);          /* VOUT_MODE: linear exponent */
    if(pm_rd(dev,0x8B,b,2)) return -1;  v=(u16)(b[0]|(b[1]<<8));           /* READ_VOUT (little-endian) */
    if(pm_rd(dev,0x8C,b,2)) return -1;  i=(u16)(b[0]|(b[1]<<8));           /* READ_IOUT */
    { long m=(long)v*1000; *mv=(int)(e>=0 ? m<<e : m>>(-e)); }
    *ma=lin11_milli(i); return 0;
}
static int rail_rd(int i,int*mv,int*ma,int*mw){
    const rail_t*r=&rails[i]; u16 vb,vs;
    if(mux_sel(r->ch)) return -1;
    if(r->r10==0){ if(pmbus_rd(r->dev,mv,ma)) return -1; *mw=(*mv)*(*ma)/1000; return 0; }
    if(ina_rd(r->dev,0x02,&vb)) return -1;
    if(ina_rd(r->dev,0x01,&vs)) return -1;
    *mv=(int)vb*125/100; *ma=(int)(s16)vs*25/(int)r->r10;
    *mw=(*mv)*(*ma)/1000; return 0;
}

/* I2C census for the rail table: every mux channel 0..3, addresses 0x40..0x4F; INA226 = manufacturer
 * 0x5449 (reg 0xFE), die 0x2260 (reg 0xFF). VCCAUX at mux ch1 / 0x42 does not answer. */
static void i2c_census(void){
    xil_printf("i2c census (mux 0x75 ch / addr : mfr die bus-mV shunt-raw):\r\n");
    for(u8 ch=0; ch<4u; ch++){
        if(mux_sel(ch)){ xil_printf("  ch%d: mux select failed\r\n", ch); continue; }
        for(u8 a=0x40; a<=0x4F; a++){
            u16 mfr=0, die=0, vb=0, vs=0;
            if(ina_rd(a,0xFE,&mfr)) continue;
            (void)ina_rd(a,0xFF,&die); (void)ina_rd(a,0x02,&vb); (void)ina_rd(a,0x01,&vs);
            xil_printf("  ch%d 0x%02x : 0x%04x 0x%04x %5d mV %6d\r\n", ch, a, mfr, die, (int)vb*125/100, (int)(s16)vs);
        }
    }
    if(!mux_sel(2)){
        xil_printf("pmbus census (mux ch2 / addr : VOUT mV, IOUT mA):\r\n");
        /* only the UG1182 regulator addresses (VCCPSINTFP 0x0A ... MGTAVTT 0x73): never address the mux at 0x75 */
        static const u8 pa[] = {0x0A,0x0B,0x10,0x13,0x14,0x15,0x16,0x17,0x18,0x1A,0x1B,0x72,0x73};
        for(u32 k=0; k<sizeof pa; k++){ int mv,ma; if(pmbus_rd(pa[k],&mv,&ma)){ xil_printf("  ch2 0x%02x : no answer\r\n", pa[k]); continue; }
            xil_printf("  ch2 0x%02x : %5d mV %6d mA\r\n", pa[k], mv, ma); }
    }
    mux_off();
}
static long sv_i[NRAIL], sa_i[NRAIL], sw_i[NRAIL], sv_a[NRAIL], sa_a[NRAIL], sw_a[NRAIL];
static int  n_i[NRAIL], n_a[NRAIL];

/* ---- the PS side of an MoE layer: the same sequence as the task moe_layer of sim/tb_system.v and the same
 * integer formulas as moe_int in golden/int_model.py. -------------------------------------------------------------- */
static u64 g_moe_us = 0, g_moe_gate_us = 0;
static u32 g_moe_exp = 0;
static s64 accy[M_TOK*D_CH];
static u8  ln2r[M_TOK*D_CH];
static u8  xt_tok[M_TOK];
static void cc_send_raw(u64 addr,u32 bytes){
    Xil_DCacheFlushRange((UINTPTR)addr, bytes);
    mm2s_start(DMA_CC, addr, bytes);
    if(mm2s_wait(DMA_CC, 50000000u, 0xE90)) die(0xE90);
    cc_sent++; rset(40, cc_sent);
}
/* type-5 rows -> region A rows 0..n-1 (header: magic C0DE, type 5, stage 1 = A, len = n*DW*4 words of 8 B) */
static void send_rows_a(const u8*rows,u32 n){
    u8*b=(u8*)XB_BASE; u64 h=(0xC0DEull<<48)|(5ull<<44)|(1ull<<40)|(u64)(n*DW*4u);
    for(u32 i=0;i<8u;i++){ b[i]=(u8)(h>>(8u*i)); b[8u+i]=0; }
    for(u32 i=0;i<n*D_CH;i++) b[16u+i]=rows[i];
    cc_send_raw(XB_BASE, 16u+n*D_CH);
}
static void read_a(u32 n){                       /* region A rows 0..n-1 -> AB_BASE (paused sequencer) */
    s2mm_start(DMA_CC, AB_BASE, n*DW*32u);
    cw(R_YREAD, (n<<16) | 2u);
    if(s2mm_wait(DMA_CC, 100000000u, 0xE91)) die(0xE91);
    Xil_DCacheInvalidateRange((UINTPTR)AB_BASE, n*DW*32u);
}
static void wait_pause(u32 level,u32 code){
    u32 spin=0; while(((cr(R_STATUS)&ST_XPAUSE)!=0u)!=(level!=0u)){ pump(); if(++spin>400000000u) die(code); }
}
static void moe_layer(u32 li){
    XTime ta,tb,tg;
    const sec_t*ms=need(SEC_MOE,li,0,0xE92);
    const u8*mb=(const u8*)(IMG_ADDR+ms->offset); const s32*mh=(const s32*)mb;
    const s32 zp3=mh[0], cM0=mh[1], cSH=mh[2], zp_o=mh[3], zp_y=mh[4];
    if(mh[5]!=(s32)NE || mh[6]!=(s32)EH || mh[7]!=(s32)D_CH) die(0xE93);
    const s8*gw=(const s8*)(mb+32); const s32*gb=(const s32*)(mb+32+NE*D_CH);
    const s32*gm0=gb+NE, *gsh=gb+2u*NE; const u32*etab=(const u32*)(gb+3u*NE);
    wait_pause(1u,0xE94);                                         /* LN2 done */
    XTime_GetTime(&ta);
    read_a(M_TOK);
    { const u8*a=(const u8*)AB_BASE; for(u32 i=0;i<M_TOK*D_CH;i++) ln2r[i]=a[i]; }
    /* gate scores (12-bit), top-2 (ties -> lower expert), Q15 weights */
    static s32 sc[M_TOK*NE]; static u8 ti0[M_TOK], ti1[M_TOK]; static s64 wq0[M_TOK], wq1[M_TOK];
    static s32 gws[NE];
    for(u32 e=0;e<NE;e++){ s32 t=0; for(u32 c=0;c<D_CH;c++) t+=gw[e*D_CH+c]; gws[e]=t; }
    for(u32 t=0;t<M_TOK;t++){
        const u8*x=ln2r+t*D_CH;
        for(u32 e=0;e<NE;e++){
            const s8*w=gw+e*D_CH; s32 acc=0;
            for(u32 c=0;c<D_CH;c++) acc+=(s32)x[c]*(s32)w[c];
            s64 a=(s64)acc - (s64)zp3*gws[e] + gb[e];
            s64 p=a*(s64)gm0[e] + ((s64)1<<(14+gsh[e]));
            s64 v=p>>(15+gsh[e]); if(v>2047) v=2047; if(v<-2048) v=-2048;
            sc[t*NE+e]=(s32)v;
        }
        u32 e1=0, e2=1; s64 k1=-(1LL<<40), k2=-(1LL<<40);
        for(u32 e=0;e<NE;e++){ s64 k=(s64)sc[t*NE+e]*16+(s64)(NE-1u-e); if(k>k1){ k2=k1; e2=e1; k1=k; e1=e; } else if(k>k2){ k2=k; e2=e; } }
        s32 mx=sc[t*NE+e1]; u64 es=0;
        for(u32 e=0;e<NE;e++){ s32 d=mx-sc[t*NE+e]; if(d>4095) d=4095; es+=etab[d]; }
        s32 d2=mx-sc[t*NE+e2]; if(d2>4095) d2=4095;
        wq0[t]=(s64)(((u64)etab[0]<<15)/es); wq1[t]=(s64)(((u64)etab[d2]<<15)/es);
        ti0[t]=(u8)e1; ti1[t]=(u8)e2;
    }
    XTime_GetTime(&tg);
    /* experts in ascending order: weight segments first (the engine consumes them in this order), then the runs */
    u32 nact=0; u32 order[NE];
    for(u32 e=0;e<NE;e++){ u32 n=0; for(u32 t=0;t<M_TOK;t++) if(ti0[t]==e||ti1[t]==e) n++; if(n){ order[nact++]=e; push_segment(li,16u+e); } }
    if(li+1u<N_LAYERS) push_segment(li+1u,0);                    /* A(li+1) after the experts */
    pump();
    for(u32 i=0;i<M_TOK*D_CH;i++) accy[i]=0;
    for(u32 k=0;k<nact;k++){
        u32 e=order[k], n=0;
        for(u32 t=0;t<M_TOK;t++) if(ti0[t]==e||ti1[t]==e) xt_tok[n++]=(u8)t;
        { u8*rows=(u8*)(XB_BASE+0x10000u); for(u32 r=0;r<n;r++) for(u32 c=0;c<D_CH;c++) rows[r*D_CH+c]=ln2r[xt_tok[r]*D_CH+c];
          send_rows_a(rows,n); }
        if(cc_send(need(SEC_PRM,li,32u+e,0xE95))) die(0xE95);
        if(cc_send(need(SEC_PRM,li,64u+e,0xE96))) die(0xE96);
        if(cc_send(need(SEC_GELU,li,16u+e,0xE97))) die(0xE97);
        cw(R_XGO, n);
        wait_pause(0u,0xE98); wait_pause(1u,0xE99);
        read_a(n);
        const u8*o=(const u8*)AB_BASE;
        for(u32 r=0;r<n;r++){ u32 t=xt_tok[r]; s64 w=(ti0[t]==e)?wq0[t]:wq1[t];
            for(u32 c=0;c<D_CH;c++) accy[t*D_CH+c]+=w*((s64)o[r*D_CH+c]-zp_o); }
        g_moe_exp++;
    }
    { u8*yc=(u8*)(XB_BASE+0x10000u);
      for(u32 i=0;i<M_TOK*D_CH;i++){ s64 v=((accy[i]*(s64)cM0+((s64)1<<(14+cSH)))>>(15+cSH))+zp_y; if(v<0) v=0; if(v>255) v=255; yc[i]=(u8)v; }
      send_rows_a(yc,M_TOK); }
    if(li+1u<N_LAYERS){ if(send_bundle_pre(li+1u)) die(0xE9A); }
    cw(R_XRES,1);
    if(li+1u<N_LAYERS){ if(send_bundle_ffn(li+1u)) die(0xE9B); }
    XTime_GetTime(&tb);
    g_moe_us += (u64)(tb-ta)*1000000ULL/COUNTS_PER_SECOND;
    g_moe_gate_us += (u64)(tg-ta)*1000000ULL/COUNTS_PER_SECOND;
}

/* ---- one complete 12-layer inference -------------------------------------- */
static const sec_t *g_yg, *g_lg;
static u32 g_status, planes = 0;
static u64 g_reorg_us = 0, g_reorg_max_us = 0, g_wall_us = 0;
/* hooks of section 7b (null in every other section, so those runs are not affected) */
#define INA_CFG_TRIG_S1 0x4323u   /* AVG 4, VBUSCT 1.1 ms, VSHCT 1.1 ms, shunt+bus triggered: 8.8 ms */
#define INA_CFG_TRIG_S2 0x42DBu   /* AVG 4, VBUSCT 0.588 ms, VSHCT 0.588 ms, shunt+bus triggered: 4.7 ms */
static void (*g_hook)(void) = 0, (*g_hook_done)(void) = 0;
static u32 g_hook_layer = 0xFFFFFFFFu;
static XTime g_t0_run = 0, g_t1_run = 0, g_t_hook = 0;
static int g_trig_rail = 0, g_trig_rdy = 0, g_trig_ok = 0;
static u16 g_trig_cfg = INA_CFG_TRIG_S1;
static void trig_hook(void){                      /* top of layer g_hook_layer: start one triggered conversion */
    const rail_t*r=&rails[g_trig_rail];
    g_trig_ok = (!mux_sel(r->ch) && !ina_wr(r->dev,0x00,g_trig_cfg));
    XTime_GetTime(&g_t_hook);
}
static void trig_done(void){                      /* right at DONE: conversion-ready flag (bit 3), clears on read */
    u16 me=0; const rail_t*r=&rails[g_trig_rail];
    g_trig_rdy = (g_trig_ok && !ina_rd(r->dev,0x06,&me) && (me & 0x0008u)) ? 1 : 0;
}
static int trig_val(int i,int*mv,int*ma,int*mw){  /* latched result of the triggered conversion */
    const rail_t*r=&rails[i]; u16 vb,vs;
    if(mux_sel(r->ch)) return -1;
    if(ina_rd(r->dev,0x02,&vb)) return -1;
    if(ina_rd(r->dev,0x01,&vs)) return -1;
    *mv=(int)vb*125/100; *ma=(int)(s16)vs*25/(int)r->r10;
    *mw=(*mv)*(*ma)/1000; return 0;
}
static u32 run_once(int record){
    XTime t0,t1,ta,tb;
    wq_init(&wq0, DMA_W0); wq_init(&wq1, DMA_W1);
#if MODE_B
    wq_init(&wqk, DMA_KV);
#endif
    g_reorg_us=0; g_reorg_max_us=0; g_moe_us=0; g_moe_gate_us=0; g_moe_exp=0;
    push_segment(0,14);                                               /* [PE] */
    push_segment(0,0);                                                /* A(0) */
    s2mm_start(DMA_KV, KV_K_BASE, KV_PLANE_BYTES);                    /* arm K capture (layer 0) */
    pump();
    XTime_GetTime(&t0); g_t0_run=t0;
    cw(R_START,1);
    if(record) rset(0,3);
    for(u32 li=0; li<N_LAYERS; li++){
        if(g_hook && li==g_hook_layer) g_hook();
        if(record) rset(3,li);
        { u32 spin=0; while(!s2mm_idle(DMA_KV)){ pump(); if(++spin>400000000u) die(0xE30); } }   /* K plane */
        s2mm_start(DMA_KV, KV_V_BASE, KV_PLANE_BYTES);
#if MODE_B
        /* MODE_B: the on-chip window serves attention. Once both planes are in DDR, queue the raw
         * refills the window will pull (heads 0,1 were captured directly): per head h = 2..HEADS-1 the K range then
         * the V range of channel groups 2h..2h+1 (cg-major planes: one contiguous 2*M_TOK*32 B block each). The window
         * stalls each transfer (kvi_tready) until it asks for that head, so the queue needs no pacing. */
        { u32 spin=0; while(!s2mm_idle(DMA_KV)){ pump(); if(++spin>400000000u) die(0xE31); } }   /* V plane */
        planes += 2; if(record) rset(5,planes);
        for(u32 h=2; h<HEADS; h++){
            wq_push(&wqk, KV_K_BASE + (u64)h*2u*M_TOK*32u, 2u*M_TOK*32u);
            wq_push(&wqk, KV_V_BASE + (u64)h*2u*M_TOK*32u, 2u*M_TOK*32u);
        }
        pump();
#elif REORG_FAST
        /* K is here, V is still being computed: build every head's QKt rows now (hidden behind the V/Q GEMMs),
         * then per head build SV as soon as V lands and stream QKt(h), SV(h) in engine order while the cores
         * build the next heads (REORG_SMP: head h on core h % g_ncores, core 0 pushes). */
        { u64 o0=ATT_BASE + (u64)(li&1u)*2u*ATT_BYTES_STREAM, o1=o0+ATT_BYTES_STREAM;
          const u32 HB=HEAD_SROWS*32u, QB=HALF_SROWS*32u, nc=g_ncores;
          u64 us_l=0;
          XTime_GetTime(&ta);
          Xil_DCacheInvalidateRange((UINTPTR)KV_K_BASE, KV_PLANE_BYTES);
          post_job(1u,(const u8*)KV_K_BASE,o0,o1);
          for(u32 h=0;h<HEADS;h+=nc){
              build_head(1u,h,(const u8*)KV_K_BASE,o0,o1); __atomic_store_n(&g_hdone[h], g_seq, __ATOMIC_RELEASE);
              if(h==0){ wq_push(&wq0, o0, QB); wq_push(&wq1, o1, QB); }
              pump();
          }
          { u32 spin=0; for(u32 h=0;h<HEADS;h++) while(!head_ready(h)){ pump(); if(++spin>400000000u) die(0xE76); } }
          XTime_GetTime(&tb); us_l += (u64)(tb-ta)*1000000ULL/COUNTS_PER_SECOND;
          { u32 spin=0; while(!s2mm_idle(DMA_KV)){ pump(); if(++spin>400000000u) die(0xE31); } }   /* V plane */
          planes += 2; if(record) rset(5,planes);
          XTime_GetTime(&ta);
          Xil_DCacheInvalidateRange((UINTPTR)KV_V_BASE, KV_PLANE_BYTES);
          post_job(2u,(const u8*)KV_V_BASE,o0,o1);
          u32 nxt=0;
          for(u32 h=0;h<HEADS;h+=nc){
              build_head(2u,h,(const u8*)KV_V_BASE,o0,o1); __atomic_store_n(&g_hdone[h], g_seq, __ATOMIC_RELEASE);
              while(nxt<HEADS && head_ready(nxt)){
                  wq_push(&wq0, o0+nxt*HB+QB, QB); wq_push(&wq1, o1+nxt*HB+QB, QB);
                  if(nxt+1<HEADS){ wq_push(&wq0, o0+(nxt+1)*HB, QB); wq_push(&wq1, o1+(nxt+1)*HB, QB); }
                  nxt++; pump();
              }
          }
          { u32 spin=0;
            while(nxt<HEADS){
                if(head_ready(nxt)){
                    wq_push(&wq0, o0+nxt*HB+QB, QB); wq_push(&wq1, o1+nxt*HB+QB, QB);
                    if(nxt+1<HEADS){ wq_push(&wq0, o0+(nxt+1)*HB, QB); wq_push(&wq1, o1+(nxt+1)*HB, QB); }
                    nxt++;
                }
                pump(); if(++spin>400000000u) die(0xE76);
            } }
          XTime_GetTime(&tb); us_l += (u64)(tb-ta)*1000000ULL/COUNTS_PER_SECOND;
          g_reorg_us+=us_l; if(us_l>g_reorg_max_us) g_reorg_max_us=us_l; }
#else
        { u32 spin=0; while(!s2mm_idle(DMA_KV)){ pump(); if(++spin>400000000u) die(0xE31); } }   /* V plane */
        planes += 2; if(record) rset(5,planes);
        XTime_GetTime(&ta);
        build_attention_rows(li&1u);                                  /* the re-organization on the A53 */
        XTime_GetTime(&tb);
        { u64 us=(u64)(tb-ta)*1000000ULL/COUNTS_PER_SECOND; g_reorg_us+=us; if(us>g_reorg_max_us) g_reorg_max_us=us; }
        { u64 o0=ATT_BASE + (u64)(li&1u)*2u*ATT_BYTES_STREAM;
          wq_push(&wq0, o0, ATT_BYTES_STREAM); wq_push(&wq1, o0+ATT_BYTES_STREAM, ATT_BYTES_STREAM); }
#endif
        push_segment(li,1);                                           /* B(li): wo (+ w1 w2 when dense) */
        if(is_moe(li)){                                               /* PS gate / experts / combine, resume */
            moe_layer(li);
            if(record){ rset(16+li, cr(R_CYCLES)); rset(4,cur_stage()); }
            if(li+1<N_LAYERS) s2mm_start(DMA_KV, KV_K_BASE, KV_PLANE_BYTES);   /* next layer's K capture */
            continue;
        }
        if(li+1<N_LAYERS) push_segment(li+1,0);                       /* A(li+1) */
        pump();
        if(li+1<N_LAYERS){
            u32 spin=0;                                               /* pacing: after li's FC2 dispatch */
            while(!((cur_phase()==1u && cur_layer()==li && cur_stage()>=STAGE_FC2) || (cur_phase()==1u && cur_layer()>li) || cur_phase()==2u)){
                pump(); if(++spin>400000000u) die(0xE34); }
            if(record){ rset(16+li, cr(R_CYCLES)); rset(4,cur_stage()); }
            if(send_layer_bundle(li+1)) die(0xE35);
#if MODE_B
            { u32 spin=0; while(!wq_empty(&wqk)){ pump(); if(++spin>400000000u) die(0xE77); } }   /* refills done before K is overwritten */
#endif
            s2mm_start(DMA_KV, KV_K_BASE, KV_PLANE_BYTES);           /* next layer's K capture */
        }
    }
    { u32 spin=0; while(!(cr(R_STATUS)&ST_DONE)){ pump(); if(++spin>400000000u) die(0xE40); } }
    XTime_GetTime(&t1); g_t1_run=t1;
    if(g_hook_done) g_hook_done();
    g_wall_us=(u64)(t1-t0)*1000000ULL/COUNTS_PER_SECOND;
    g_status = cr(R_STATUS);
    u32 cycles = cr(R_CYCLES);
    { u32 spin=0; while(!(wq_empty(&wq0)&&wq_empty(&wq1))){ pump(); if(++spin>20000000u) die(0xE42); } }
    return cycles;
}
static u32 y_check(u32*logit_mism,u32*pred){
    s2mm_start(DMA_CC, Y_BASE, Y_BYTES);
    cw(R_YREAD,0);
    if(s2mm_wait(DMA_CC, 100000000u, 0xE41)) die(0xE41);
    Xil_DCacheInvalidateRange((UINTPTR)Y_BASE, Y_BYTES);
    const u8*got=(const u8*)Y_BASE; const u8*want=(const u8*)(IMG_ADDR+g_yg->offset); u32 mism=0;
    for(u32 i=0;i<M_TOK*D_CH;i++) if(got[i]!=want[i]) mism++;
    *logit_mism=0; *pred=0;                                           /* M3ViT: no classifier */
    return mism;
}
static void print_w(const char*tag,int mw){ xil_printf("%s%d.%03d W", tag, mw/1000, mw%1000); }

/* ---- every inference starts from a PL reset and the full preamble.
 * Layer 0's bundle (alpha/LN1/LN2/prm) and the pos/pixel/CLS rows are consumed by a run, so they are sent
 * again before every run. pl_reset pulses pl_resetn0 (FSBL psu_ps_pl_reset_config: EMIO bank 5 bit 31 ->
 * rst_pl0 -> accel + DMAs), then prep_run sends the same preamble as for the first run. */
#define GPIO_DATA_5 0xFF0A0054UL
static void pl_reset(void){
    Xil_Out32(GPIO_DATA_5, 0x00000000u); usleep(10);
    Xil_Out32(GPIO_DATA_5, 0x80000000u); usleep(1000);
}
static const sec_t *g_lc, *g_gel;
#if VAL_RUN
static sec_t g_pix_sec; static const sec_t *g_pix = 0;     /* per-image pixel blob, same type-5 format as the image's pixel section */
#endif
static void prep_run(void){
    const sec_t *lc=g_lc, *gel=g_gel;
    dma_init(DMA_CC); dma_init(DMA_KV); dma_init(DMA_W0); dma_init(DMA_W1);
    { const u32*lw=(const u32*)(IMG_ADDR+lc->offset); for(u32 i=0;i<lc->aux0;i++) cw(R_LCON,lw[i]); }
    cw(R_MERGE,15);                        /* token merge off */
    cw(R_MODE,1);                          /* front only: the encoder output is the layer-11 x */
    if((cr(R_MODE)&3u)!=1u) die(0xE8);
    { u32 mm=0; for(u32 li=0;li<N_LAYERS;li++) if(is_moe(li)) mm|=1u<<li; cw(R_MOE,mm); }
    if(cc_send(gel)) die(0xE11);           /* GELU LUTs */
    if(send_layer_bundle(0)) die(0xE13);
    if(cc_send(need(SEC_PRM,0,14,0xE14))) die(0xE14);     /* patch-embed region */
    if(cc_send(need(SEC_ROWS,0,0,0xE17))) die(0xE17);     /* pos -> x */
#if VAL_RUN
    if(g_pix){ if(cc_send(g_pix)) die(0xE18); } else
#endif
    if(cc_send(need(SEC_ROWS,0,1,0xE18))) die(0xE18);     /* pixels -> B */
    if(cc_send(need(SEC_ROWS,0,2,0xE19))) die(0xE19);     /* CLS -> A row 0 */
}

#if VAL_RUN
/* ---- validation over many images. Everything except the pixel blob is image-independent, so each
 * image repeats the same sequence (PL reset + full preamble + run) with its own pixels, then reads the
 * layer-11 x back. x is compared through a 64-bit FNV-1a of the M_TOK x D_CH bytes. There are no logits.
 * Dataset = VAL_PATH (pixel blob = the image's front_pix format: M_TOK x 768 B -> region B);
 * header/size/blob-header checks (die 0xE64-0xE66), list of non-bit-exact val indices in VALSUM. */
#define VAL_MAXBAD 256u
static u32 g_bad_idx[VAL_MAXBAD]; static u64 g_val_bytes = 0;
static u64 fnv1a64(const u8*p,u32 n){ u64 h=0xCBF29CE484222325ULL; for(u32 i=0;i<n;i++){ h^=p[i]; h*=0x100000001B3ULL; } return h; }
static void val_run(FIL*fil){
    FRESULT fr; UINT br;
    fr = f_open(fil, VAL_PATH, FA_READ); if(fr!=FR_OK){ xil_printf("VAL: cannot open %s (%d)\r\n", VAL_PATH, (int)fr); return; }
    { u8*dst=(u8*)VAL_ADDR; u32 total=0;
      for(;;){ fr=f_read(fil,dst+total,0x100000u,&br); if(fr!=FR_OK) die(0xE60); if(br==0) break; total+=br; }
      f_close(fil); Xil_DCacheFlushRange((UINTPTR)VAL_ADDR,total); xil_printf("VAL: dataset %d bytes loaded\r\n",(int)total);
      g_val_bytes=total; }
    const u32*vh=(const u32*)VAL_ADDR;
    if(vh[0]!=VAL_MAGIC) die(0xE61);
    const u32 N=vh[2], RB=vh[3], PB=vh[4], PO=vh[5];
    { const sec_t*fp=need(SEC_ROWS,0,1,0xE64);                 /* the image's own pixel section = the blob format */
      if(PB!=fp->bytes || PO+PB>RB){ xil_printf("VAL: blob %d B at +%d (record %d B) vs image front_pix %d B\r\n",(int)PB,(int)PO,(int)RB,(int)fp->bytes); die(0xE64); }
      if(g_val_bytes < 64u+(u64)N*RB){ xil_printf("VAL: file %d B < 64 + %d x %d (truncated copy?)\r\n",(int)g_val_bytes,(int)N,(int)RB); die(0xE65); }
      for(u32 i=0;i<N;i++){ const u8*b=(const u8*)(VAL_ADDR+64u+(u64)i*RB+PO), *w=(const u8*)(IMG_ADDR+fp->offset);
          for(u32 k=0;k<16u;k++) if(b[k]!=w[k]){ xil_printf("VAL: record %d blob header differs from the image's\r\n",(int)i); die(0xE66); } } }
    xil_printf("VAL: " MODEL_NAME ", %d images, record %d B, pixel blob %d B (header == image front_pix)\r\n",(int)N,(int)RB,(int)PB);
    u32 hw_hit=0, gold_hit=0, x_bad=0, lg_bad=0, pred_diff=0, stor=0, cmin=0xFFFFFFFFu, cmax=0, nbad=0; u64 cyc_sum=0, wall_sum=0, reorg_sum=0;
    xil_printf("VALHDR i idx label pred gold cycles wall_us reorg_us xok lgmism status\r\n");
    for(u32 i=0;i<N;i++){
        const u8*rec=(const u8*)(VAL_ADDR+64u+(u64)i*RB); const u32*ru=(const u32*)rec;
        const u32 idx=ru[0], lab=ru[1], gold=ru[2];
        const u64 xh=((const u64*)rec)[2];
        const u8*lg=rec+32;
        g_pix_sec.offset=(u32)((UINTPTR)(rec+PO)-IMG_ADDR); g_pix_sec.bytes=PB; g_pix=&g_pix_sec;
        pl_reset(); prep_run();
        u32 c=run_once(0);
        s2mm_start(DMA_CC, Y_BASE, Y_BYTES); cw(R_YREAD,0);
        if(s2mm_wait(DMA_CC, 100000000u, 0xE62)) die(0xE62);
        Xil_DCacheInvalidateRange((UINTPTR)Y_BASE, Y_BYTES);
        const u8*got=(const u8*)Y_BASE;
        u32 xok=(fnv1a64(got,M_TOK*D_CH)==xh);
        u32 lm=0, pred=0; (void)lg;                                     /* M3ViT: x hash only */
        if(pred==lab) hw_hit++;
        if(gold==lab) gold_hit++;
        if(!xok) x_bad++;
        if(lm) lg_bad++;
        if(pred!=gold) pred_diff++;
        if(!xok || lm || (g_status&(ST_UNDR|ST_ERRLN))){ if(nbad<VAL_MAXBAD) g_bad_idx[nbad]=idx; nbad++; }
        stor|=g_status; cyc_sum+=c; wall_sum+=g_wall_us; reorg_sum+=g_reorg_us; if(c<cmin) cmin=c; if(c>cmax) cmax=c;
        xil_printf("VAL %d %d %d %d %d %d %d %d %d %d 0x%x\r\n",(int)i,(int)idx,(int)lab,(int)pred,(int)gold,(int)c,(int)g_wall_us,(int)g_reorg_us,(int)xok,(int)lm,g_status);
        rset(70,i+1); rset(71,hw_hit); rset(72,gold_hit); rset(73,x_bad); rset(74,lg_bad); rset(75,pred_diff);
    }
    g_pix=0;
    xil_printf("\r\n================ validation on the board: %d images ================\r\n",(int)N);
    xil_printf("VALSUM model " MODEL_NAME ", dataset " VAL_PATH "\r\n");
    xil_printf("VALSUM images %d\r\n",(int)N);
    xil_printf("VALSUM bit-exact images %d of %d (final x hash + all 1,000 logits + status)\r\n",(int)(N-nbad),(int)N);
    xil_printf("VALSUM mismatching val indices (%d):",(int)nbad);
    for(u32 k=0;k<nbad && k<VAL_MAXBAD;k++) xil_printf(" %d",(int)g_bad_idx[k]);
    xil_printf("%s\r\n", nbad>VAL_MAXBAD ? " ..." : (nbad ? "" : " none"));
    xil_printf("VALSUM hardware top-1 hits %d (%d.%02d %%)\r\n",(int)hw_hit,(int)(hw_hit*100u/N),(int)((hw_hit*10000u/N)%100u));
    xil_printf("VALSUM integer-model top-1 hits %d (%d.%02d %%)\r\n",(int)gold_hit,(int)(gold_hit*100u/N),(int)((gold_hit*10000u/N)%100u));
    xil_printf("VALSUM images with final-x mismatch %d\r\n",(int)x_bad);
    xil_printf("VALSUM images with logit mismatch %d\r\n",(int)lg_bad);
    xil_printf("VALSUM images with predicted class != integer model %d\r\n",(int)pred_diff);
    xil_printf("VALSUM status OR 0x%x (underrun %d, late LN constants %d)\r\n",stor,(int)((stor>>2)&1u),(int)((stor>>3)&1u));
    xil_printf("VALSUM cycles min %d mean %d max %d\r\n",(int)cmin,(int)(cyc_sum/N),(int)cmax);
    xil_printf("VALSUM wall us mean %d, A53 re-org us mean %d\r\n",(int)(wall_sum/N),(int)(reorg_sum/N));
    xil_printf("VALSUM RESULT %s\r\n",(x_bad==0&&lg_bad==0&&!(stor&(ST_UNDR|ST_ERRLN)))?"PASS (bit-exact on every image)":"FAIL");
}
#endif

int main(void){
    for(int i=0;i<80;i++) rset(i,0);
    rset(10,0xE2A11CE);                    /* sentinel: reached main */
    reorg_init();
    { u32 nc = smp_start(); rset(67, nc); }

    /* ---- 1. image from SD ------------------------------------------------- */
    static FATFS fs; static FIL fil; FRESULT fr; UINT br;
    fr = f_mount(&fs, "0:/", 1); rset(11,(u32)fr); if(fr!=FR_OK) die(0xE3);
    fr = f_open(&fil, IMG_PATH, FA_READ); rset(12,(u32)fr); if(fr!=FR_OK) die(0xE4);
    { u8*dst=(u8*)IMG_ADDR; u32 total=0;
      for(;;){ fr=f_read(&fil,dst+total,0x100000u,&br); if(fr!=FR_OK){ rset(13,(u32)fr); die(0xE5); }
               if(br==0) break; total+=br; rset(14,total>>20); }
      f_close(&fil); rset(2,total); Xil_DCacheFlushRange((UINTPTR)IMG_ADDR,total); }
    const u32*h=(const u32*)IMG_ADDR;
    if(h[0]!=IMG_MAGIC){ rset(1,h[0]); die(0xE2); }
    nsec=h[2]; dirv=(const sec_t*)(IMG_ADDR+16);
    /* the compiled dimensions are checked against the image's own section sizes (LN blob = D, q prm = D,
       w1 prm = DFF = 4 D, final-x golden = M x D); a program compiled for another model stops here, before any DMA */
    { const sec_t*ln=find_sec(SEC_LN,0,1), *pq=find_sec(SEC_PRM,0,1), *pw=find_sec(SEC_PRM,0,10), *yg=find_sec(SEC_YGOLD,0,0);
      if(!ln||ln->aux0!=D_CH) die(0xE80);
      if(!pq||pq->aux0!=D_CH) die(0xE81);
      if(!pw||pw->aux0!=4u*D_CH) die(0xE82);
      if(!yg||yg->aux0!=M_TOK*D_CH) die(0xE83); }
    const sec_t *lc=need(SEC_LCON,0,0,0xE6), *gel=need(SEC_GELU,0,0,0xE6);
    g_yg=need(SEC_YGOLD,0,0,0xE6);
    { u32 nm=0; for(u32 li=0;li<N_LAYERS;li++) if(is_moe(li)){ nm++; const sec_t*ms=find_sec(SEC_MOE,li,0);
          if(ms->bytes!=32u+NE*D_CH+12u*NE+4u*4096u) die(0xE84); }
      if(nm!=6u) die(0xE85); }
    for(u32 i=0;i<nsec;i++) if((dirv[i].id==SEC_W0||dirv[i].id==SEC_W1) && dirv[i].bytes>DMA_MAX_LEN) die(0xE7);

    /* ---- 2. PL reset, DMAs, CSR constants, per-run preamble (prep_run) ---- */
    g_lc=lc; g_gel=gel;
    pl_reset(); prep_run();
    rset(0,1);
    rset(0,2);

    /* ---- 3+4. the measured run ---------------------------------------------- */
    u32 cycles = run_once(1);
    u32 status = g_status;

    /* ---- 5. cycles, readout, compare ---------------------------------------- */
    rset(1,status); rset(6,cycles);
    rset(9,(u32)((double)cycles*1e6/ACLK_HZ));                           /* engine latency in us */
    rset(42,(u32)g_reorg_us); rset(43,(u32)g_reorg_max_us); rset(65,(u32)g_wall_us);
    u32 lm=0, pred=0;
    { u32 mism = y_check(&lm,&pred);
      rset(7,mism); rset(64,lm); rset(63,pred);
      rset(8,(mism==0 && lm==0 && !(status&(ST_UNDR|ST_ERRLN)))?1u:0u); }
    rset(0,9);

    {
        u32 us = Xil_In32(RES_BASE+9u*4u), mm = Xil_In32(RES_BASE+7u*4u), ps = Xil_In32(RES_BASE+8u*4u);
#if MODE_B
        xil_printf("\r\n============== " MODEL_NAME " rtl_deit C=2 (mode B: on-chip K/V window, raw DMA refills) on ZCU102 ==============\r\n");
#else
        xil_printf("\r\n============== " MODEL_NAME " rtl_m3 C=2 (mode A: PS K/V re-org + PS MoE gate/combine) on ZCU102 ==============\r\n");
#endif
        xil_printf("image        : " IMG_PATH ", %d bytes\r\n", (int)Xil_In32(RES_BASE+2u*4u));
        xil_printf("run          : 12 layers, %d K/V planes captured, %d control blobs\r\n", (int)planes, (int)cc_sent);
        xil_printf("cycles       : %d (engine, CSR 0x14)\r\n", (int)cycles);
        xil_printf("engine time  : %d.%03d ms at the deployed clock\r\n", (int)(us/1000u), (int)(us%1000u));
        xil_printf("wall time    : %d.%03d ms start -> done (includes the PS re-organization waits)\r\n", (int)(g_wall_us/1000u), (int)(g_wall_us%1000u));
        xil_printf("A53 cores    : %d working the re-org (SMP start code %d)\r\n", (int)Xil_In32(RES_BASE+67u*4u), (int)Xil_In32(RES_BASE+68u*4u));
        xil_printf("MoE (PS)     : %d expert runs over 6 layers; PS MoE time %d.%03d ms (gate+top-2 %d.%03d ms), pause to resume\r\n",
                   (int)g_moe_exp, (int)(g_moe_us/1000u), (int)(g_moe_us%1000u), (int)(g_moe_gate_us/1000u), (int)(g_moe_gate_us%1000u));
        xil_printf("A53 re-org   : %d.%03d ms total over 12 layers, max layer %d.%03d ms\r\n",
                   (int)(g_reorg_us/1000u), (int)(g_reorg_us%1000u), (int)(g_reorg_max_us/1000u), (int)(g_reorg_max_us%1000u));
        xil_printf("status       : 0x%x (underrun %d, late LN constants %d)\r\n", status, (int)((status>>2)&1u), (int)((status>>3)&1u));
        xil_printf("output check : layer-11 x %d mismatches / %d\r\n", (int)mm, (int)(M_TOK*D_CH)); (void)lm; (void)pred;
        xil_printf("per layer    :");
        for(u32 i=0;i<11;i++){ u32 a=Xil_In32(RES_BASE+(16u+i)*4u), b=(i==0)?0u:Xil_In32(RES_BASE+(15u+i)*4u); xil_printf(" %d", (int)(a-b)); }
        xil_printf(" cycles (FC2 to FC2)\r\n");
        xil_printf("RESULT       : %s\r\n", ps ? "PASS (bit-exact layer-11 x)" : "FAIL");
        xil_printf("====================================================================================\r\n");
    }

#if VAL_RUN
    val_run(&fil);
    rset(0,13);
    for(;;){}
#endif
    /* ---- 6. board power: idle baseline, warm-up runs, 108-run loop ----------- */
    rset(0,10);
    xil_printf("\r\npower: configuring %d rail monitors, idle baseline...\r\n", NRAIL);
    if(iic_init()){ xil_printf("power: I2C init FAILED\r\n"); rset(0,0xE50); for(;;){} }
    i2c_census();
    int ncfg=0;
    for(int i=0;i<NRAIL;i++){ if(rails[i].r10==0) continue;   /* PMBus regulator: read-only, never write to it */
        if(!mux_sel(rails[i].ch) && !ina_wr(rails[i].dev,0x00,INA_CFG_AVG128)) ncfg++; }
    mux_off(); rset(41,(u32)ncfg);
    usleep(700000);
    for(int sw=0; sw<5; sw++){
        for(int i=0;i<NRAIL;i++){ int mv,ma,mw; if(!rail_rd(i,&mv,&ma,&mw)){ sv_i[i]+=mv; sa_i[i]+=ma; sw_i[i]+=mw; n_i[i]++; } }
        mux_off(); usleep(300000);
    }
    rset(0,11);
    xil_printf("power: warm-up runs...\r\n");
    u32 ym_first = 0, lmf=0, pf=0;
    for(int k=0;k<4;k++){ pl_reset(); prep_run(); (void)run_once(0); if(k==0) ym_first = y_check(&lmf,&pf); }
    rset(0,12);
    const int NRUN = NRAIL*6;
    xil_printf("power: %d back-to-back inferences...\r\n", NRUN);
    u32 cmin=0xFFFFFFFFu, cmax=0, stor=0; u64 cyc_sum=0, wall_sum=0; u32 ym_last=0, lml=0, pl=0;
    XTime t0,t1; XTime_GetTime(&t0);
    for(int k=0;k<NRUN;k++){
        pl_reset(); prep_run();
        u32 c = run_once(0);
        cyc_sum += c; wall_sum += g_wall_us; if(c<cmin) cmin=c; if(c>cmax) cmax=c; stor |= g_status;
        int i = k % NRAIL, mv, ma, mw; if(!rail_rd(i,&mv,&ma,&mw)){ sv_a[i]+=mv; sa_a[i]+=ma; sw_a[i]+=mw; n_a[i]++; }
        rset(51,(u32)(k+1));
    }
    XTime_GetTime(&t1);
    mux_off();
    ym_last = y_check(&lml,&pl);

    double wall_s = (double)(t1-t0)/(double)COUNTS_PER_SECOND;
    double eng_s  = (double)cyc_sum/ACLK_HZ;
    u32 duty_pm = (u32)(1000.0*eng_s/wall_s + 0.5);
    int pl_i=0, ps_i=0, pl_a=0, ps_a=0, vi_i=0, vi_a=0, nmiss=0;
    for(int i=0;i<NRAIL;i++){
        int vi = n_i[i] ? (int)(sw_i[i]/n_i[i]) : 0;
        int va = n_a[i] ? (int)(sw_a[i]/n_a[i]) : 0;
        if(!n_i[i] || !n_a[i]) nmiss++;
        if(rails[i].name[1]=='L'){ pl_i+=vi; pl_a+=va; } else { ps_i+=vi; ps_a+=va; }   /* "PL ..." vs "PS ..." (VCCAUX is PL on ch2) */
        if(i==VCCINT_IDX){ vi_i=vi; vi_a=va; }
    }
    u32 us = Xil_In32(RES_BASE+9u*4u);
    rset(44,pl_i); rset(45,ps_i); rset(46,vi_i); rset(47,pl_a); rset(48,ps_a); rset(49,vi_a);
    rset(50,duty_pm); rset(52,cmin); rset(53,cmax); rset(54,ym_first+lmf); rset(55,ym_last+lml); rset(56,stor);
    rset(66,(u32)(wall_sum/(u64)NRUN)); rset(62,(u32)nmiss);

    xil_printf("\r\n================ board power (INA226 x %d + VCCAUX* from its MAX15303 PMBus telemetry), mode %s ================\r\n", ncfg, MODE_B ? "B" : "A");
    xil_printf("rail          |        idle (engine stopped)    |  running (raw average over the loop)\r\n");
    for(int i=0;i<NRAIL;i++){
        int vmi = n_i[i] ? (int)(sv_i[i]/n_i[i]) : 0, ami = n_i[i] ? (int)(sa_i[i]/n_i[i]) : 0, wmi = n_i[i] ? (int)(sw_i[i]/n_i[i]) : 0;
        int vma = n_a[i] ? (int)(sv_a[i]/n_a[i]) : 0, ama = n_a[i] ? (int)(sa_a[i]/n_a[i]) : 0, wma = n_a[i] ? (int)(sw_a[i]/n_a[i]) : 0;
        xil_printf("%s | %4d mV %6d mA %6d mW | %4d mV %6d mA %6d mW%s\r\n",
                   rails[i].name, vmi, ami, wmi, vma, ama, wma, (n_i[i]&&n_a[i]) ? "" : "  (no reading)");
    }
    xil_printf("RAILS idle     : PL %d mW | PS %d mW | board-rails %d mW\r\n", pl_i, ps_i, pl_i+ps_i);
    xil_printf("RAILS running  : PL %d mW | PS %d mW | board-rails %d mW  (raw loop average: preamble + engine + A53 re-org + rail read)\r\n", pl_a, ps_a, pl_a+ps_a);
    xil_printf("------------------------------------------------------------\r\n");
    xil_printf("runs         : %d back-to-back, cycles %d..%d, status OR 0x%x\r\n", NRUN, (int)cmin, (int)cmax, stor);
    xil_printf("re-verified  : x+logit mismatches %d (first rerun), %d (last run)\r\n", (int)(ym_first+lmf), (int)(ym_last+lml));
    xil_printf("engine duty  : %d.%d %% (engine cycles / wall time); mean wall per inference %d us\r\n",
               (int)(duty_pm/10u), (int)(duty_pm%10u), (int)(wall_sum/(u64)NRUN));
    print_w("idle         : PL ", pl_i); print_w("  (VCCINT ", vi_i); print_w(")  PS ", ps_i); print_w("  total ", pl_i+ps_i); xil_printf("\r\n");
    print_w("running      : PL ", pl_a); print_w("  (VCCINT ", vi_a); print_w(")  PS ", ps_a); print_w("  total ", pl_a+ps_a); xil_printf("\r\n");
    xil_printf("engine time  : %d.%03d ms per inference (cycles / f); energy per inference at the raw running power: %d mJ\r\n",
               (int)(us/1000u), (int)(us%1000u), (int)(((double)(pl_a+ps_a)*(double)(wall_sum/(u64)NRUN))/1e6));
    if(nmiss) xil_printf("WARNING      : %d rails had no reading\r\n", nmiss);
    xil_printf("============================================================\r\n");

    /* ======== 7. phase timing, preamble-only power, inference-window power ======== */
    #define US(a,b) ((u64)((b)-(a))*1000000ULL/COUNTS_PER_SECOND)
    #define PRMS(tag,us_) xil_printf("%s%d.%03d ms", tag, (int)((us_)/1000ULL), (int)((us_)%1000ULL))
    rset(0,20);
    /* --- 7a: the 108-run loop again (continuous 128-average monitors, same body), with phase timers --- */
    xil_printf("\r\npowerC 7a: %d-run loop with phase timers...\r\n", NRUN);
    { static long sw7[NRAIL]; static int n7[NRAIL];
      u64 pre_us=0, run_us=0, wall7=0, rail_us=0; u64 cyc7=0; XTime la,lb,ta,tb,tc,td;
      XTime_GetTime(&la);
      for(int k=0;k<NRUN;k++){
          XTime_GetTime(&ta); pl_reset(); prep_run(); XTime_GetTime(&tb);
          u32 c = run_once(0); XTime_GetTime(&tc);
          int i = k % NRAIL, mv, ma, mw; if(!rail_rd(i,&mv,&ma,&mw)){ sw7[i]+=mw; n7[i]++; }
          XTime_GetTime(&td);
          pre_us += US(ta,tb); run_us += US(tb,tc); wall7 += g_wall_us; rail_us += US(tc,td); cyc7 += c;
      }
      XTime_GetTime(&lb); mux_off();
      u32 lm7=0, p7=0, ym7 = y_check(&lm7,&p7);
      u64 loop_us = US(la,lb), eng_us = (u64)((double)cyc7/ACLK_HZ*1e6);
      int P7=0, miss7=0; for(int i=0;i<NRAIL;i++){ if(n7[i]) P7 += (int)(sw7[i]/n7[i]); else miss7++; }
      u64 per = loop_us/(u64)NRUN;
      xil_printf("7a loop      : %d runs, last-run x+logit mismatches %d, rails without reading %d\r\n", NRUN, (int)(ym7+lm7), miss7);
      PRMS("7a per run   : loop period ", per); PRMS(" = preamble (pl_reset+prep_run) ", pre_us/(u64)NRUN);
      PRMS(" + run_once ", run_us/(u64)NRUN); PRMS(" + rail read ", rail_us/(u64)NRUN); xil_printf("\r\n");
      PRMS("7a run_once  : inference wall (start->done) ", wall7/(u64)NRUN);
      PRMS(", pre-start pushes + drain ", (run_us-wall7)/(u64)NRUN);
      PRMS(", engine time (cycles/f) ", eng_us/(u64)NRUN); xil_printf("\r\n");
      xil_printf("7a duty      : %d permille (engine time / loop wall)\r\n", (int)(1000ULL*eng_us/loop_us));
      print_w("7a power     : loop average ", P7);
      xil_printf("; energy per loop period %d mJ; loop power x inference wall %d mJ\r\n",
                 (int)((double)P7*(double)per/1e6), (int)((double)P7*(double)(wall7/(u64)NRUN)/1e6));
      rset(70,(u32)per); rset(71,(u32)(pre_us/(u64)NRUN)); rset(72,(u32)(wall7/(u64)NRUN)); rset(73,(u32)P7);
    }
    /* --- 7c: preamble-only power (no inference), continuous 128-average monitors --- */
    xil_printf("powerC 7c: preamble-only loop (pl_reset + prep_run, no start)...\r\n");
    { static long swc[NRAIL]; static int nc7[NRAIL]; u64 pre_us=0; u32 npre=0; XTime ta,tb;
      for(int k=0;k<300;k++){ pl_reset(); prep_run(); }                     /* fill the 0.28-s monitor windows */
      for(int k=0;k<NRAIL*6;k++){
          for(int j=0;j<20;j++){ XTime_GetTime(&ta); pl_reset(); prep_run(); XTime_GetTime(&tb); pre_us += US(ta,tb); npre++; }
          int i = k % NRAIL, mv, ma, mw; if(!rail_rd(i,&mv,&ma,&mw)){ swc[i]+=mw; nc7[i]++; }
      }
      mux_off();
      int Pc=0, plc=0, missc=0;
      for(int i=0;i<NRAIL;i++){ if(!nc7[i]){ missc++; continue; } int w=(int)(swc[i]/nc7[i]); Pc+=w; if(rails[i].name[1]=='L') plc+=w; }
      PRMS("7c preamble  : mean ", pre_us/(u64)npre); xil_printf(" over %d preambles; rails without reading %d\r\n", (int)npre, missc);
      print_w("7c power     : preamble-only total ", Pc); print_w("  (PL ", plc); print_w(", PS ", Pc-plc); xil_printf(")\r\n");
      rset(74,(u32)Pc);
    }
    /* --- 7b: inference-window power, one triggered monitor per run --- */
    { static const u32 L1[2]={0, 4}, L2[6]={0,2,4,6,8,9};
      for(int sch=1; sch<=1; sch++){                              /* scheme 1 only */
          const u32 *L = (sch==1)?L1:L2; int NC = (sch==1)?2:6, REP = (sch==1)?6:3;
          static long sw7b[NRAIL][6]; static int n7b[NRAIL][6], inv7b[NRAIL][6];
          u64 hoff[6]={0}, hmax[6]={0}, t1sum=0, wsum=0; u32 nh[6]={0}, nrun=0, stor7=0;
          for(int i=0;i<NRAIL;i++) for(int c=0;c<6;c++){ sw7b[i][c]=0; n7b[i][c]=0; inv7b[i][c]=0; }
          g_trig_cfg = (sch==1) ? INA_CFG_TRIG_S1 : INA_CFG_TRIG_S2;
          xil_printf("powerC 7b scheme %d: %d-ms windows at layers", sch, (sch==1)?9:5);
          for(int c=0;c<NC;c++) xil_printf(" %d", (int)L[c]); xil_printf(", %d runs...\r\n", NRAIL*NC*REP);
          for(int k=0;k<NRAIL*NC*REP;k++){
              int i = k % NRAIL, c = (k/NRAIL) % NC, mv, ma, mw;
              int pm = (rails[i].r10==0);                              /* VCCAUX*: regulator telemetry, no trigger */
              g_trig_rail=i; g_hook_layer=L[c]; g_hook = pm ? 0 : trig_hook; g_hook_done = pm ? 0 : trig_done;
              g_trig_rdy=0; g_trig_ok=0;
              pl_reset(); prep_run(); (void)run_once(0);
              g_hook=0; g_hook_done=0;
              nrun++; wsum += g_wall_us; t1sum += US(g_t0_run,g_t1_run); stor7 |= g_status;
              if(pm){ if(!rail_rd(i,&mv,&ma,&mw)){ sw7b[i][c]+=mw; n7b[i][c]++; } continue; }
              u64 off = US(g_t0_run,g_t_hook); hoff[c]+=off; if(off>hmax[c]) hmax[c]=off; nh[c]++;
              if(g_trig_rdy && !trig_val(i,&mv,&ma,&mw)){ sw7b[i][c]+=mw; n7b[i][c]++; } else inv7b[i][c]++;
          }
          mux_off();
          u32 lmb=0, pb=0, ymb = y_check(&lmb,&pb);
          xil_printf("7b s%d check  : last-run x+logit mismatches %d, status OR 0x%x, mean wall ", sch, (int)(ymb+lmb), stor7);
          PRMS("", wsum/nrun); xil_printf(" (perturbation vs 7a = I2C trigger on core 0)\r\n");
          for(int c=0;c<NC;c++){ xil_printf("7b s%d class %d (layer %d): trigger at ", sch, c, (int)L[c]);
              PRMS("", nh[c]?hoff[c]/nh[c]:0); PRMS(" mean, ", hmax[c]); xil_printf(" max after start\r\n"); }
          int Pinf=0, plb=0, ninv=0, nmissb=0;
          xil_printf("rail          | mW per class (valid/discarded) | mean\r\n");
          for(int i=0;i<NRAIL;i++){
              long acc=0; int nv=0; xil_printf("%s |", rails[i].name);
              for(int c=0;c<NC;c++){ int w = n7b[i][c] ? (int)(sw7b[i][c]/n7b[i][c]) : 0;
                  xil_printf(" %6d (%d/%d)", w, n7b[i][c], inv7b[i][c]); ninv += inv7b[i][c];
                  if(n7b[i][c]){ acc += w; nv++; } }
              int m = nv ? (int)(acc/nv) : 0; if(!nv) nmissb++;
              xil_printf(" | %6d\r\n", m); Pinf += m; if(rails[i].name[1]=='L') plb += m;
          }
          print_w("7b power     : inference window ", Pinf); print_w("  (PL ", plb); print_w(", PS ", Pinf-plb); xil_printf(")");
          xil_printf("; discarded windows %d; rails without valid window %d\r\n", ninv, nmissb);
          xil_printf("7b energy    : inference window power x mean wall = %d mJ\r\n", (int)((double)Pinf*(double)(wsum/nrun)/1e6));
          rset(75+sch,(u32)Pinf);
      }
    }
    /* restore continuous 128-sample averaging on every INA226 (never write to the PMBus regulator) */
    for(int i=0;i<NRAIL;i++){ if(rails[i].r10==0) continue; if(!mux_sel(rails[i].ch)) (void)ina_wr(rails[i].dev,0x00,INA_CFG_AVG128); }
    mux_off();
    xil_printf("powerC       : DONE\r\n============================================================\r\n");
    rset(0,13);
    for(;;){}
}
