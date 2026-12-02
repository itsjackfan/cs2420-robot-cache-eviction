"""Raw memory attention by slot, one panel per RoboMME task (MME-VLA teacher, full 32-frame memories).
attn_calls.npz: attn_CF = attention per call (x uniform, as A in analyze_residual.py), task_C = task of each call,
video_CF = slot holds a conditioning-video frame (frame index < exec_start_idx). Bars stack the attention a slot
receives while holding a video frame and while holding a rollout frame (sum = mean attention of the slot).
Dims: C full-memory checked calls, F memory slots (32).
Usage: python plot_slot_attn_task.py <frame-importance results dir>."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

out = Path(sys.argv[1])
f = np.load(out / "attn_calls.npz")
attn_CF, task_C, video_CF = f["attn_CF"], f["task_C"], f["video_CF"]
tasks = sorted(set(task_C))
slot_F = np.arange(1, 33)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
fig, axes = plt.subplots(4, 4, figsize=(14, 9), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.35, wspace=0.08))
fig.suptitle("Raw attention each memory slot receives, by task", x=0.06, ha="left", fontsize=14, fontweight="bold")
fig.text(0.06, 0.918, "MME-VLA on RoboMME, averaged over decisions with a full 32-frame memory (n = decisions);\n"
         "dashed line = equal share; % video = share of memory frames from the conditioning video", color="#555", fontsize=10.5)
for ax, t in zip(axes.flat, tasks):
    m = task_C == t
    video_F = (attn_CF[m] * video_CF[m]).mean(0)
    ax.bar(slot_F, video_F, width=0.7, color="#3f6fd8", label="conditioning video frame")
    ax.bar(slot_F, attn_CF[m].mean(0) - video_F, bottom=video_F, width=0.7, color="#b35c25", label="rollout frame")
    ax.axhline(1, color="#555", ls="--", lw=0.8)
    ax.set_title(t, loc="left", fontsize=10.5, fontweight="bold")
    ax.text(16.5, 2.95, f"n = {m.sum()}, {video_CF[m].mean():.0%} video", ha="center", va="top", color="#555", fontsize=9)
    ax.grid(axis="y", color="#e6e6e6"), ax.set_axisbelow(True), ax.tick_params(colors="#555", length=0)
    ax.set_xticks([1, 8, 16, 24, 32]), ax.set_xlim(0.2, 32.8)
for ax in axes.flat[len(tasks):]:
    ax.set_visible(False)
fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.9, 0.985), frameon=False, ncol=2)
fig.supxlabel("Memory slot (1 = oldest frame, 32 = newest)", color="#555", fontsize=11, y=0.05)
fig.supylabel("Attention share (1 = equal share)", color="#555", fontsize=11, x=0.075)
fig.savefig(out / "slot_attn_task.png", dpi=150, bbox_inches="tight")
print({t: (int((task_C == t).sum()), round(float(video_CF[task_C == t].mean()), 2), round(float(video_CF[task_C == t][:, 0].mean()), 2)) for t in tasks})
