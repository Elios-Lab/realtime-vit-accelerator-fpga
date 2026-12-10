// ============================================================================
//  wl_seq_route.v -- stage -> buffer routing decode of the sequencer.
//
//  This table is the dataflow. A wrong entry does not error, hang, or fail
//  elaboration: it routes a stage's output into the wrong buffer. The decode
//  is kept in its own module so that it can be checked entry by entry.
//
//  BUFFERS. The on-chip FM buffer (wl_fmbuf) has two regions. An engine
//  stage reads one region and writes the other:
//
//    A  tokens x D     LN output, SV context, FC2 output
//    B  tokens x DFF   K, V and Q landing zones, softmax probabilities,
//                      Wo output, FC1 output (GELU fused)
//
//  The residual stream x stays in the LayerNorm block (LN input, RES
//  output). K and V land in separate slot ranges of B, selected by
//  f_region_v, so CAP can drain K while the V GEMM writes (one read and one
//  write per bank).
//
//  src_sel / dst_sel encoding: 1 = region A, 2 = region B. QKt sends its
//  scores to the softmax unit (dst_sel 3).
// ============================================================================

module wl_seq_route #(
  parameter PE_IN_B = 0          // 1 = pixels in B, PE output to A (PE_K > D); 0 = pixels in A, PE output to B
) (
  input  wire [3:0] stage,
  output reg  [1:0] src_sel,      // engine FM source
  output reg  [1:0] dst_sel,      // engine output destination
  output reg        uses_engine,
  output reg        f_region_v,   // K vs V landing region inside region B
  output reg        res_go_here,  // this stage launches the residual pass
  output reg        ln_go_here    // this stage launches a LayerNorm pass
);
  localparam ST_LN1=0, ST_Q=1, ST_K=2, ST_V=3, ST_CAPW=4, ST_QKT=5,
             ST_SV=6, ST_WO=7, ST_RES1=8, ST_LN2=9, ST_FC1=10,
             ST_GELU=11, ST_FC2=12, ST_RES2=13;

  always @* begin
    src_sel = 2'd0; dst_sel = 2'd0; uses_engine = 1'b0;
    f_region_v = 1'b0; res_go_here = 1'b0; ln_go_here = 1'b0;
    case (stage)
      //  1 = region A (tokens x D), 2 = region B (tokens x DFF); stage map
      //  in wl_fmbuf.v. LN writes A (LN block port); offsets live in
      //  wl_accel_core.
      ST_LN1:  ln_go_here = 1'b1;                        // x -> A
      ST_Q:    begin uses_engine=1; src_sel=2'd1; dst_sel=2'd2; end  // A -> B 12..23
      ST_K:    begin uses_engine=1; src_sel=2'd1; dst_sel=2'd2;      // A -> B 0..11
               f_region_v=1'b0; end
      ST_V:    begin uses_engine=1; src_sel=2'd1; dst_sel=2'd2;      // A -> B 24..35
               f_region_v=1'b1; end
      ST_CAPW: ;                                         // B -> DRAM (CAP)
      ST_QKT:  begin uses_engine=1; src_sel=2'd2; dst_sel=2'd3; end  // B(Q) -> smx
      ST_SV:   begin uses_engine=1; src_sel=2'd2; dst_sel=2'd1; end  // B(probs) -> A ctx
      ST_WO:   begin uses_engine=1; src_sel=2'd1; dst_sel=2'd2; end  // A(ctx) -> B 12..23
      ST_RES1: res_go_here = 1'b1;                       // x + B -> x
      ST_LN2:  ln_go_here  = 1'b1;                       // x -> A
      ST_FC1:  begin uses_engine=1; src_sel=2'd1; dst_sel=2'd2; end  // A -> B (GELU fused)
      ST_GELU: ;
      ST_FC2:  begin uses_engine=1; src_sel=2'd2; dst_sel=2'd1; end  // B -> A
      ST_RES2: res_go_here = 1'b1;                       // x + A -> x
      //  Front / back (reference design, Table IV): patch embedding reads
      //  the image pixels from A (host-loaded), writes embeddings to B slots
      //  0..11 (row 0 = the host-loaded CLS embedding, not overwritten); the
      //  classifier reads the final-LN output from A, writes logits to B
      4'd14:   begin uses_engine=1; src_sel=PE_IN_B ? 2'd2 : 2'd1; dst_sel=PE_IN_B ? 2'd1 : 2'd2; end  // ST_PE (PE_IN_B swaps A and B)
      4'd15:   begin uses_engine=1; src_sel=2'd1; dst_sel=2'd2; end  // ST_HEAD
      default: ;
    endcase
  end
endmodule
