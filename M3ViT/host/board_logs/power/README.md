# Power runs (ZCU102, SD boot, 199.98 MHz)

Log: `uart0_session.log` (one boot per model). Programs: `host/app_power_c/` of each design, the board program with
the phase timing of section 7. Every output is bit-exact in every run.

| Model | Latency | Idle / running power | Loop period = preamble + inference + rail read | Loop power (energy) | Preamble power | Inference interval |
|---|---|---|---|---|---|---|
| ViT-Tiny | 4.006 ms | 8.281 / 8.973 W | 6.558 = 1.136 + 4.006 + 1.414 ms | 9.163 W (60.1 mJ) | 8.254 W | 39.0 mJ (9.75 W) |
| ViT-S | 10.279 ms | 8.455 / 10.049 W | 12.836 = 1.154 + 10.262 + 1.416 ms | 10.242 W (131.5 mJ) | 8.478 W | 109.7 mJ (10.69 W) |
| M3ViT | 18.888 ms | 10.693 / 10.866 W | 21.368 = 1.162 + 18.790 + 1.414 ms | 10.885 W (232.6 mJ) | 10.772 W | 204.8 mJ (10.90 W) |

The energy of the inference interval is the loop energy minus the preamble and rail-read time multiplied by the
preamble power, as for ViT-B (`ViT-B/host/app_power_c/README.md`).

The session log also holds two boots of the same bitstreams with DeiT-T and DeiT-S weights. The article does not use
them.
