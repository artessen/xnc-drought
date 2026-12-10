"""Plots the scaling benchmark (docs/scaling.png) from the lines printed by benchmarks/unit.py.

Usage: python benchmarks/plot_scaling.py scaling.log [docs/scaling.png]
where scaling.log holds the 'ncores=... time=...s ...' lines written by run_scaling.sh.
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "docs/scaling.png"
rows = [tuple(map(float, m.groups())) for m in
        (re.search(r"ncores=(\d+) .*time=([\d.]+)s", line) for line in open(log)) if m]
n = [int(r[0]) for r in rows]
t = [r[1] for r in rows]
speedup = [t[0] / x for x in t]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
a1.plot(n, t, "o-", c="C0")
a1.set_xscale("log", base=2); a1.set_xticks(n, [str(k) for k in n])
a1.set_xlabel("worker processes (ncores)"); a1.set_ylabel("wall time (s)"); a1.set_ylim(0, None)
a1.set_title("Wall time")
a2.plot(n, speedup, "o-", c="C0", label="measured")
a2.plot(n, [min(k, 8) for k in n], "--", c="0.5", lw=1, label="ideal (8 physical cores)")
a2.set_xscale("log", base=2); a2.set_xticks(n, [str(k) for k in n])
a2.set_xlabel("worker processes (ncores)"); a2.set_ylabel("speed-up"); a2.set_ylim(0, None)
a2.set_title("Speed-up over 1 process"); a2.legend(frameon=False, fontsize=8)
fig.suptitle("Dekadal SPI-3, ERA5 0.25°, 0-70°E × 34-72°N, 1991-2025 (Ryzen 7 5700X, 64 GB)", fontsize=9)
fig.tight_layout()
fig.savefig(out, dpi=150)
print("wrote", out, list(zip(n, t)))
