#!/usr/bin/env python3
"""Energy figures of Sec. VI-C (Table V, Table VI) from the two ZCU102 board logs.

Usage:
    python3 power_energy.py [POWER_LOG] [POWER_C_LOG]
Defaults: board_logs/uart_board_power.log and board_logs/uart_power_c.log

POWER_LOG   log of the program host/app_board_power: idle and running power of the 18 rails over the
            108-inference loop, engine latency.
POWER_C_LOG log of the program host/app_power_c (same bitstream and image): the same loop with phase
            timers (section 7a) and a preamble-only loop (section 7c).

Computed:
  * energy per loop iteration      = running power (POWER_LOG) x loop period (POWER_C_LOG, 7a)
  * energy of the inference interval, by subtraction (POWER_C_LOG only):
        loop energy (7a power x 7a period)
      - (preamble + pre-start pushes/drain + rail read) x preamble-only power (7c)
  * power over the inference interval = that energy / inference wall time (7a)
  * energy efficiency               = throughput (GOP of one inference / board latency of POWER_LOG) / that power

In the output, the tag in brackets at the start of a line names the board session of the log the values
come from: the first tag is POWER_LOG, the second POWER_C_LOG.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG_P = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "board_logs/uart_board_power.log"
LOG_C = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "board_logs/uart_power_c.log"

# One ViT-B inference: patch embedding, 12 encoder layers, classifier (MAC x 2).
T, D, DFF, H, DH, P, NCLS = 197, 768, 3072, 12, 64, 196, 1000
MACS = P * 768 * D + 12 * (T * D * 3 * D + 2 * H * T * T * DH + T * D * D + 2 * T * D * DFF) + D * NCLS
GOP = 2 * MACS / 1e9


def grab(text, pattern, name):
    m = re.search(pattern, text, re.M)
    if not m:
        sys.exit(f"cannot find {name} (pattern {pattern!r})")
    return float(m.group(1))


p = LOG_P.read_text(errors="replace")
c = LOG_C.read_text(errors="replace")

# --- POWER_LOG (program app_board_power) ---
idle_w = grab(p, r"^RAILS idle\s*:.*board-rails (\d+) mW", "idle power") / 1e3
run_w = grab(p, r"^RAILS running\s*:.*board-rails (\d+) mW", "running power") / 1e3
lat_ms = grab(p, r"^engine time\s*:\s*([\d.]+) ms per inference", "engine time per inference")

# --- POWER_C_LOG (program app_power_c, phase timers) ---
period = grab(c, r"^7a per run\s*:\s*loop period ([\d.]+) ms", "7a loop period")
pre = grab(c, r"^7a per run\s*:.*preamble \(pl_reset\+prep_run\) ([\d.]+) ms", "7a preamble")
rail = grab(c, r"^7a per run\s*:.*rail read ([\d.]+) ms", "7a rail read")
wall = grab(c, r"^7a run_once\s*:\s*inference wall \(start->done\) ([\d.]+) ms", "7a inference wall")
push = grab(c, r"^7a run_once\s*:.*pre-start pushes \+ drain ([\d.]+) ms", "7a pushes + drain")
loop_w = grab(c, r"^7a power\s*:\s*loop average ([\d.]+) W", "7a loop power")
pre_w = grab(c, r"^7c power\s*:\s*preamble-only total ([\d.]+) W", "7c preamble-only power")

loop_mj_c = loop_w * period                      # W x ms = mJ
overhead_ms = pre + push + rail
inf_mj = loop_mj_c - overhead_ms * pre_w
inf_w = inf_mj / wall
thr = GOP / (lat_ms * 1e-3)                       # GOP/s at the board latency of POWER_LOG

print(f"GOP per inference                      {GOP:.3f}")
print(f"[11-04] idle / running power (18 rails) {idle_w:.3f} / {run_w:.3f} W")
print(f"[11-04] board latency                   {lat_ms:.3f} ms  -> {thr:,.1f} GOP/s")
print(f"[11-10] loop period                     {period:.3f} ms = preamble {pre:.3f} + pushes/drain {push:.3f}"
      f" + inference {wall:.3f} + rail read {rail:.3f}")
print(f"energy per loop iteration               {run_w:.3f} W x {period:.3f} ms = {run_w * period:.1f} mJ"
      f"   (running power of 11-04, loop period of 11-10)")
print(f"[11-10] loop energy                     {loop_w:.3f} W x {period:.3f} ms = {loop_mj_c:.1f} mJ")
print(f"[11-10] overhead energy                 {overhead_ms:.3f} ms x {pre_w:.3f} W = {overhead_ms * pre_w:.1f} mJ")
print(f"inference interval energy               {inf_mj:.1f} mJ over {wall:.3f} ms = {inf_w:.3f} W")
print(f"energy efficiency                       {thr:,.1f} GOP/s / {inf_w:.3f} W = {thr / inf_w:.1f} GOP/s/W"
      f"   (per interval: {GOP:.3f} GOP / {inf_mj:.1f} mJ = {GOP / inf_mj * 1e3:.1f} GOP/J)")
