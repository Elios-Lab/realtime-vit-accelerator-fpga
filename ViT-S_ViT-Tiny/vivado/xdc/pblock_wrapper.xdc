# pblock_wrapper.xdc -- floorplan of the block-design logic around the array (C=2), used together with
# pblock_rows.xdc and PINTOP=0 (no pb_top pblock for the wrapper modules).
# Only the two weight DMAs are placed in clock-region row Y0, next to the PS ports HP0/HP1 (X1Y0/X1Y1).
# The wrapper modules (lcon, 16 parameter banks, LN weight banks, weight FIFO + pack, CSRs) have no pblock,
# so the placer can put them near their consumers in the array.
create_pblock pb_dmaw
add_cells_to_pblock pb_dmaw [get_cells -quiet {sys_i/dma_w0 sys_i/dma_w1}]
resize_pblock pb_dmaw -add {CLOCKREGION_X1Y0:CLOCKREGION_X3Y0}
# The sequencer units without DSP or block RAM (u_mrg, u_main, u_cop) stay out of row Y0 and column X0.
create_pblock pb_sequ
add_cells_to_pblock pb_sequ [get_cells -hier -filter {NAME =~ */u_seq/u_mrg || NAME =~ */u_seq/u_main || NAME =~ */u_seq/u_cop}]
resize_pblock pb_sequ -add {SLICE_X29Y180:SLICE_X96Y419 SLICE_X36Y60:SLICE_X96Y179}
# High-fanout nets: the resets go on a BUFG, the address and stage nets are replicated per clock region.
set rst [get_nets -quiet [list sys_i/accel/inst/p_0_in sys_i/rst_pl0_peripheral_aresetn]]
set_property CLOCK_BUFFER_TYPE BUFG $rst
set addr [get_nets -quiet [list \
  sys_i/accel/inst/u_sys/prm_addr_obs[0] sys_i/accel/inst/u_sys/prm_addr_obs[1] sys_i/accel/inst/u_sys/prm_addr_obs[2] \
  sys_i/accel/inst/u_sys/prm_slice[3] sys_i/accel/inst/u_sys/prm_slice[4] sys_i/accel/inst/u_sys/prm_slice[5] \
  sys_i/accel/inst/u_sys/u_seq/u_main/stage_kind[0] sys_i/accel/inst/u_sys/u_seq/u_main/stage_kind[1] \
  sys_i/accel/inst/u_sys/lnw_wr_addr[0] sys_i/accel/inst/u_sys/lnw_wr_addr[1] sys_i/accel/inst/u_sys/lnw_wr_addr[2] \
  sys_i/accel/inst/u_sys/lnw_wr_addr[3] sys_i/accel/inst/u_sys/lnw_wr_addr[4] sys_i/accel/inst/u_sys/lnw_wr_addr[5] ]]
set_property MAX_FANOUT_MODE CLOCK_REGION $addr
