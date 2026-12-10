# Board runs of the M3ViT encoder (ZCU102, SD boot, 199.98 MHz)

Log: `uart0_full_session.log` (all runs of the session). Program: `../app/main.c`. The power runs are in `power/`.

| Run | Result |
|---|---|
| One image and power loop | PASS, bit-exact output of layer 11 (24,768 values); 3,770,382 cycles = 18.853 ms; 86 expert runs; 108 runs between 3,745,303 and 3,755,194 cycles, all bit-exact |
| 500 Cityscapes validation images | PASS, 500 of 500 bit-exact against the integer model (hash of the encoder output); 3,743,113 / 3,775,223 / 3,826,221 cycles (min / mean / max) |

A dense layer takes about 40,500 cycles (0.20 ms). A mixture-of-experts layer takes 560,000 to 593,000 cycles
(about 2.9 ms), most of it in the PS program (gate, top-2 choice, combine), while the accelerator waits at the pauses.

M3ViT has no classifier. The summary lines of the validation program that mention logits and top-1 hits report the
hash check of the encoder output.
