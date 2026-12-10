# boot_common.sh -- sourced by build_boot.sh. Needs: XSA BIT ACLK_HZ PF APPN SRC SRCN SYMS OUT SDDIR IMG IMGN [VAL VALN] BOOTN
#   1. Vitis platform from the XSA (standalone, Cortex-A53 core 0, xilffs for the SD card), 2. the board program,
#   3. BOOT.BIN = FSBL + bitstream + program (bootgen), 4. the SD-card folder with the memory image (+ validation file).
VITIS=${VITIS:-${XILINX_VITIS:-/tools/Xilinx/Vitis/2024.1}}
[ -f "$XSA" ] || { echo "MISSING XSA: $XSA (run ../vivado/run_build.sh, or set XSA)"; exit 1; }
[ -f "$BIT" ] || { echo "MISSING BIT: $BIT (set BIT to the bitstream of the same build)"; exit 1; }
[ -f "$IMG" ] || { echo "MISSING IMG: $IMG"; exit 1; }
[ -z "${VALN:-}" ] || [ -f "${VAL:-}" ] || { echo "MISSING VAL: '${VAL:-}' (validation file, see README)"; exit 1; }
WS=$OUT/ws; SD=$OUT/sd; rm -rf "$WS" "$SD"; mkdir -p "$OUT" "$SD"
echo "XSA $XSA"; echo "BIT $BIT"; echo "ACLK_HZ $ACLK_HZ"; echo "program $SRC ($SYMS)"
{
  echo "setws $WS"
  echo "platform create -name $PF -hw $XSA -os standalone -proc psu_cortexa53_0"
  echo "domain active standalone_domain"
  echo "bsp setlib xilffs"
  echo "bsp config fs_interface 1"
  echo "platform generate"
  echo "app create -name $APPN -platform $PF -template {Empty Application(C)}"
  echo "file copy -force $SRC $WS/$APPN/src/$SRCN"
  echo "app config -name $APPN libraries xilffs"
  for s in ACLK_HZ=$ACLK_HZ.0 $SYMS; do echo "app config -name $APPN define-compiler-symbols $s"; done
  echo "app config -name $APPN compiler-optimization {Optimize more (-O2)}"
  echo "app build -name $APPN"
  echo "puts BUILD_BOOT_APP_DONE"
} > "$OUT/build_app.tcl"
"$VITIS/bin/xsct" "$OUT/build_app.tcl" > "$OUT/build_app.log" 2>&1 || true
grep -q BUILD_BOOT_APP_DONE "$OUT/build_app.log" || { echo "XSCT BUILD FAILED, see $OUT/build_app.log"; tail -20 "$OUT/build_app.log"; exit 1; }
ELF=$(find "$WS/$APPN" -name "$APPN.elf" | head -1)
FSBL=$(find "$WS/$PF" -name "zynqmp_fsbl.elf" -o -name "fsbl*.elf" | head -1)
[ -n "$ELF" ] && [ -n "$FSBL" ] || { echo "MISSING program or FSBL ELF in $WS"; exit 1; }
cp -f "$FSBL" "$SD/fsbl_a53.elf"; cp -f "$BIT" "$SD/$BOOTN.bit"; cp -f "$ELF" "$SD/$BOOTN.elf"
printf 'the_ROM_image:\n{\n\t[bootloader, destination_cpu=a53-0] fsbl_a53.elf\n\t[destination_device=pl] %s.bit\n\t[destination_cpu=a53-0] %s.elf\n}\n' $BOOTN $BOOTN > "$SD/$BOOTN.bif"
( cd "$SD" && "$VITIS/bin/bootgen" -image $BOOTN.bif -arch zynqmp -o BOOT.BIN -w on > "$OUT/bootgen.log" 2>&1 ) || { echo "BOOTGEN FAILED, see $OUT/bootgen.log"; exit 1; }
mkdir -p "$SD/$SDDIR"; cp -f "$IMG" "$SD/$SDDIR/$IMGN"
[ -z "${VALN:-}" ] || cp -f "$VAL" "$SD/$SDDIR/$VALN"
( cd "$SD" && md5sum BOOT.BIN $SDDIR/* $BOOTN.bit $BOOTN.elf fsbl_a53.elf > md5sums.txt; echo "$(md5sum < "$XSA" | cut -d' ' -f1)  $(basename "$XSA") (XSA)" >> md5sums.txt; cat md5sums.txt )
echo "SD card: copy $SD/BOOT.BIN and the folder $SD/$SDDIR to the FAT partition, boot mode SW6 = SD, UART 115200 baud."
echo "BUILD_BOOT_DONE $OUT"
