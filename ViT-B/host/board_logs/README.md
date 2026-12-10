# Board runs of the ViT-B design (ZCU102, SD boot, 199.98 MHz)

| Log | Program | Content |
|---|---|---|
| `uart_board_power.log` | `../app_board_power/` | first inference and the 108-iteration loop with the power rails |
| `uart_power_c.log` | `../app_power_c/` | the same, followed by the phase timing of section 7 |

All outputs are bit-exact in both runs (the encoder output and the 1,000 logits).

| Item | Value | Log |
|---|---|---|
| Latency | 5,773,273 cycles = 28.869 ms | `uart_board_power.log` |
| Idle / running power (18 rails) | 8.508 W / 11.056 W | `uart_board_power.log` |
| Loop period | 31.454 ms = preamble 1.191 + inference 28.840 + stream pushes and drain 0.003 + rail read 1.417 ms | `uart_power_c.log`, 7a |
| Loop power and energy | 11.014 W, 346 mJ per loop period | `uart_power_c.log`, 7a |
| Power of the preamble alone | 8.220 W | `uart_power_c.log`, 7c |
| Energy of the inference interval | 346.4 mJ - 2.611 ms x 8.220 W = 325.0 mJ (11.27 W) | computed |

`python3 ../power_energy.py` recomputes the last row and the energy efficiency (108.0 GOP/s/W) from the two logs.
