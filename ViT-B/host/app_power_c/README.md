# Power program (`power_c`)

`main.c` is the board program of `../app_board_power/` with one more section (7) after the usual power table of
section 6. Sections 1 to 6 run as in that program: latency, bit-exact check of the encoder output and the logits, and the
108-iteration loop with the power rails.

Section 7 measures where the energy of one loop iteration goes.

- 7a: the 108-iteration loop again with phase timers. The loop period is split into the preamble (PL reset and run
  preparation), the inference, and the rail read. It prints the loop power and the energy per loop period.
- 7c: the preamble alone. 300 warm-up preambles, then 108 rail reads, each after 20 preambles. It gives the power of
  the phases outside the inference.
- 7b: the power inside the inference window. In each run one INA226 monitor starts a triggered conversion at a
  chosen layer and is read when the accelerator signals done. Windows that are not finished by then are discarded
  and counted.

The energy per inference in the article is the loop energy of 7a minus the preamble and rail-read time multiplied
by the power of 7c (325 mJ, 11.27 W). `../power_energy.py` recomputes it from `../board_logs/uart_power_c.log`.

Build: `bash ../build_boot.sh power_c`. The program uses the same SD-card files as `board_power` (`vite/vite_c2.img`).
