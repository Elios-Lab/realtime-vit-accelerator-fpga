# pblock_rows.xdc -- row-major floorplan of the eight WLCUs (C=2 columns x 4 stages), one pblock per WLCU.
# Column 0: every WLCU gets one clock-region row across X0+X1 (DSP columns 0..11 = 12 x 24 = 288 DSPs,
# about 49 CLB columns wide). The chain order stays adjacent (Y6 -> Y3).
# Column 1: ST0/ST1 use 2-row X2+X3 blocks (144 DSPs per row). ST2/ST3 are one-row strips across X1..X3
# at Y2 and Y1 (144+96+48 = 288 DSPs).
# The whole Y0 row (PS side) stays free for the AXI wrapper and the weight front-end. X0 Y0-2 has no fabric.
# The cell names start at u_grid/. build.tcl re-roots them to the block-design hierarchy.
create_pblock pb_c0_s0
add_cells_to_pblock pb_c0_s0 [get_cells {u_grid/G_COL[0].WL.u_col/G_ST[0].u_wlcu}]
resize_pblock pb_c0_s0 -add {CLOCKREGION_X0Y6:CLOCKREGION_X1Y6}
create_pblock pb_c0_s1
add_cells_to_pblock pb_c0_s1 [get_cells {u_grid/G_COL[0].WL.u_col/G_ST[1].u_wlcu}]
resize_pblock pb_c0_s1 -add {CLOCKREGION_X0Y5:CLOCKREGION_X1Y5}
create_pblock pb_c0_s2
add_cells_to_pblock pb_c0_s2 [get_cells {u_grid/G_COL[0].WL.u_col/G_ST[2].u_wlcu}]
resize_pblock pb_c0_s2 -add {CLOCKREGION_X0Y4:CLOCKREGION_X1Y4}
create_pblock pb_c0_s3
add_cells_to_pblock pb_c0_s3 [get_cells {u_grid/G_COL[0].WL.u_col/G_ST[3].u_wlcu}]
resize_pblock pb_c0_s3 -add {CLOCKREGION_X0Y3:CLOCKREGION_X1Y3}
create_pblock pb_c1_s0
add_cells_to_pblock pb_c1_s0 [get_cells {u_grid/G_COL[1].WL.u_col/G_ST[0].u_wlcu}]
resize_pblock pb_c1_s0 -add {CLOCKREGION_X2Y5:CLOCKREGION_X3Y6}
create_pblock pb_c1_s1
add_cells_to_pblock pb_c1_s1 [get_cells {u_grid/G_COL[1].WL.u_col/G_ST[1].u_wlcu}]
resize_pblock pb_c1_s1 -add {CLOCKREGION_X2Y3:CLOCKREGION_X3Y4}
create_pblock pb_c1_s2
add_cells_to_pblock pb_c1_s2 [get_cells {u_grid/G_COL[1].WL.u_col/G_ST[2].u_wlcu}]
resize_pblock pb_c1_s2 -add {CLOCKREGION_X1Y2:CLOCKREGION_X3Y2}
create_pblock pb_c1_s3
add_cells_to_pblock pb_c1_s3 [get_cells {u_grid/G_COL[1].WL.u_col/G_ST[3].u_wlcu}]
resize_pblock pb_c1_s3 -add {CLOCKREGION_X1Y1:CLOCKREGION_X3Y1}
