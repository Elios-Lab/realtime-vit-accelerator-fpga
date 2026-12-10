#!/bin/bash
# UART0 logger of the board runs (ViT-Tiny / ViT-S / M3ViT): survives power cycles. Stop BOTH this loop and its cat child.
D=${1:-.}    # folder that receives uart0.log
while true; do
  until [ -e /dev/ttyUSB0 ]; do sleep 0.2; done
  sleep 0.3
  stty -F /dev/ttyUSB0 115200 raw -echo cs8 -cstopb -parenb 2>/dev/null
  cat /dev/ttyUSB0 >> $D/uart0.log 2>/dev/null
  sleep 0.5
done
