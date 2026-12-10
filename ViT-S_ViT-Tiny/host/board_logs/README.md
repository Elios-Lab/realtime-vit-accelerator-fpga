# Board runs of ViT-S and ViT-Tiny (ZCU102, SD boot, 199.98 MHz)

Logs: `uart0.log` (all runs of the session), `uart_vitt_single.log` (first single-image run of ViT-Tiny),
`uart0_snapshot.log`. `uartlog.sh` is the UART logger. The power runs are in `power/`.

| Run | Result |
|---|---|
| ViT-Tiny, one image and power loop | PASS, bit-exact encoder output and logits; 804,196 cycles = 4.021 ms; 108 runs between 799,210 and 804,030 cycles, all bit-exact |
| ViT-Tiny, 1,000 images | PASS, 1,000 of 1,000 bit-exact against the integer model; 794,951 / 798,403 / 801,629 cycles (min / mean / max) |
| ViT-S, one image and power loop | PASS, bit-exact encoder output and logits; 2,059,718 cycles = 10.299 ms; 108 runs between 2,053,062 and 2,060,878 cycles, all bit-exact |
| ViT-S, 1,000 images | PASS, 1,000 of 1,000 bit-exact against the integer model; 2,044,874 / 2,052,030 / 2,058,197 cycles (min / mean / max) |

The 1,000 images are one validation image per ImageNet class. The run checks that the board and the integer model
agree bit for bit; it is not an accuracy measurement.
