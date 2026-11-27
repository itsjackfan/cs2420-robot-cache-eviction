"""How many RoboMME action labels say "hold still"? Execution steps only, delta = target minus current eef pose.
Idle step: position delta < 0.5 mm, rotation delta < 0.002 rad, gripper label unchanged from the previous step.
Per task: idle share overall, in the first 15 / 45 execution steps, median idle run at execution start, and the
median position delta. Dims: N steps, A action (7). Usage: python idle_labels.py <converted h5 dir>"""
from pathlib import Path
import sys

import h5py
import numpy as np

from src.robomme import to_delta

POS, ROT = 5e-4, 2e-3
total = []
for p in sorted(Path(sys.argv[1]).glob("*.h5")):
    idle, first15, first45, runs, mag = [], [], [], [], []
    with h5py.File(p) as f:
        for e in f:
            g = f[e]
            exe = ~g["video"][:]
            d_NA = to_delta(g["action"][:], g["state"][:])[exe]
            grip_N = g["action"][:, 6][exe]
            still_N = (np.linalg.norm(d_NA[:, :3], axis=1) < POS) & (np.abs(d_NA[:, 3:6]).max(1) < ROT)
            still_N &= np.r_[True, grip_N[1:] == grip_N[:-1]]
            idle.append(still_N), first15.append(still_N[:15]), first45.append(still_N[:45])
            runs.append(np.argmin(still_N) if not still_N.all() else len(still_N))
            mag.append(np.linalg.norm(d_NA[:, :3], axis=1))
    cat = np.concatenate
    total.append(cat(idle))
    print(f"{p.stem:17s} idle {cat(idle).mean():.2f} | first 15 steps {cat(first15).mean():.2f} | first 45 "
          f"{cat(first45).mean():.2f} | idle run at start: median {np.median(runs):.0f} steps | "
          f"median position delta {np.median(cat(mag)) * 1e3:.2f} mm")
print(f"all tasks: idle {np.concatenate(total).mean():.2f}")
