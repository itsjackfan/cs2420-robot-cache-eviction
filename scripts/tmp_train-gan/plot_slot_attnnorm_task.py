"""Position-normalised memory attention by slot, one panel per RoboMME task (MME-VLA teacher, full 32-frame memories).
Position-normalised attention z = (attention - slot mean) / slot std, mean and std over all calls of all tasks.
slot_attnnorm_task.png: mean z per slot, split by whether the slot held a conditioning-video or a rollout frame.
slot_attnnorm_top4_task.png: share of each call's top-4 z frames per slot (x 32, 1 = equal share), stacked by frame type.
attn_calls.npz: attn_CF (x uniform), task_C, video_CF (slot holds a frame before exec_start_idx).
Dims: C full-memory checked calls, F memory slots (32).
Usage: python plot_slot_attnnorm_task.py <frame-importance results dir>."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

VIDEO, ROLLOUT = "#3f6fd8", "#b35c25"

out = Path(sys.argv[1])
f = np.load(out / "attn_calls.npz")
attn_CF, task_C, video_CF = f["attn_CF"], f["task_C"], f["video_CF"]
z_CF = (attn_CF - attn_CF.mean(0)) / attn_CF.std(0)
top_CF = np.zeros_like(video_CF)
np.put_along_axis(top_CF, np.argsort(-z_CF, 1)[:, :4], True, 1)
tasks = sorted(set(task_C))
slot_F = np.arange(1, 33)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def grid(title, subtitle, ylabel, draw, name):
    fig, axes = plt.subplots(4, 4, figsize=(14, 9), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.45, wspace=0.08, top=0.86))
    fig.suptitle(title, x=0.06, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.06, 0.918, subtitle, color="#555", fontsize=10.5)
    for ax, t in zip(axes.flat, tasks):
        m = task_C == t
        draw(ax, m)
        ax.set_title(t, loc="left", fontsize=10.5, fontweight="bold", pad=14)
        ax.text(0, 1.01, f"n = {m.sum()}, {video_CF[m].mean():.0%} video", transform=ax.transAxes, ha="left",
                va="bottom", color="#555", fontsize=9)
        ax.grid(axis="y", color="#e6e6e6"), ax.set_axisbelow(True), ax.tick_params(colors="#555", length=0)
        ax.set_xticks([1, 8, 16, 24, 32]), ax.set_xlim(0.2, 32.8)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.9, 0.985), frameon=False,
               ncol=2)
    fig.supxlabel("Memory slot (1 = oldest frame, 32 = newest)", color="#555", fontsize=11, y=0.05)
    fig.supylabel(ylabel, color="#555", fontsize=11, x=0.075)
    fig.savefig(out / name, dpi=150, bbox_inches="tight")


def mean_z(ax, m):
    for sel, dx, color, label in ((video_CF[m], -0.2, VIDEO, "conditioning video frame"),
                                  (~video_CF[m], 0.2, ROLLOUT, "rollout frame")):
        with np.errstate(invalid="ignore"):
            z_F = (z_CF[m] * sel).sum(0) / sel.sum(0)
        ax.bar(slot_F + dx, np.nan_to_num(z_F), width=0.4, color=color, label=label)
    ax.axhline(0, color="#555", lw=0.8)


def top4(ax, m):
    video_F = (top_CF[m] & video_CF[m]).sum(0) / (4 * m.sum()) * 32
    rollout_F = (top_CF[m] & ~video_CF[m]).sum(0) / (4 * m.sum()) * 32
    ax.bar(slot_F, video_F, width=0.7, color=VIDEO, label="conditioning video frame")
    ax.bar(slot_F, rollout_F, bottom=video_F, width=0.7, color=ROLLOUT, label="rollout frame")
    ax.axhline(1, color="#555", ls="--", lw=0.8)


sub = ("MME-VLA on RoboMME, decisions with a full 32-frame memory (n = decisions); z = (attention - slot mean) / slot std, "
       "pooled over tasks;\n")
grid("Position-normalised attention each memory slot receives, by task",
     sub + "bars = mean z of calls where the slot held that frame type (0 = average for the slot)",
     "Position-normalised attention (z-score)", mean_z, "slot_attnnorm_task.png")
grid("Top-4 position-normalised attention picks per slot, by task",
     sub + "dashed line = equal share; % video = share of memory frames from the conditioning video",
     "Share of top-4 picks (1 = equal share)", top4, "slot_attnnorm_top4_task.png")
