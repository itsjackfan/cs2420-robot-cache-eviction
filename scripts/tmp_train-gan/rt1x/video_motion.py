"""Does the arm move in a rollout video? Prints mean |frame - previous frame| and |frame - first frame| over time, and
saves a contact sheet of 12 evenly spaced frames. Dims: F frames, H height, W width, C rgb.
Usage: python video_motion.py <video.mp4> [...]"""
from pathlib import Path
import sys

import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

for path in map(Path, sys.argv[1:]):
    video_FHWC = iio.imread(path).astype(np.float32)
    F = len(video_FHWC)
    step_F = np.abs(np.diff(video_FHWC, axis=0)).mean((1, 2, 3))
    first_F = np.abs(video_FHWC - video_FHWC[0]).mean((1, 2, 3))
    print(f"{path.name}: {F} frames; |frame - previous| mean {step_F.mean():.3f}, frames with change > 0.5: "
          f"{(step_F > 0.5).sum()}; |frame - first| at 25/50/75/100%: "
          f"{[round(float(first_F[int(q * (F - 1))]), 2) for q in (0.25, 0.5, 0.75, 1)]}")
    idx = np.linspace(0, F - 1, 12).astype(int)
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.5))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(video_FHWC[i].astype(np.uint8)), ax.set_title(f"frame {i}", fontsize=9), ax.axis("off")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".sheet.png"), dpi=70)
