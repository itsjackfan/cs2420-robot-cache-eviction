"""Memory attention by frame id instead of slot, one panel per RoboMME task (MME-VLA teacher, full 32-frame memories).
x = frame index - exec_start_idx (< 0: conditioning video, >= 0: rollout), BIN frames per bar; each (call, slot) counts
once for the frame it held, so a frame contributes once per call it was sampled into memory.
frame_attn_task.png: mean raw attention (x uniform). frame_attnnorm_task.png: mean position-normalised attention
z = (attention - slot mean) / slot std (pooled over all calls). frame_attnnorm_top4_task.png: pick rate of each call's
top-4 z frames, x 8 (1 = equal share: picked as often as a random 4 of 32).
Dims: C full-memory checked calls, F memory slots (32).
Usage: python plot_frame_attn_task.py <frame-importance results dir>."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

BIN, VIDEO, ROLLOUT = 16, "#3f6fd8", "#b35c25"

out = Path(sys.argv[1])
f = np.load(out / "attn_calls.npz")
attn_CF, task_C = f["attn_CF"], f["task_C"]
z_CF = (attn_CF - attn_CF.mean(0)) / attn_CF.std(0)
top_CF = np.zeros(attn_CF.shape, bool)
np.put_along_axis(top_CF, np.argsort(-z_CF, 1)[:, :4], True, 1)
rel_CF = f["frame_CF"] - f["exec_start_C"][:, None]
tasks = sorted(set(task_C))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def grid(value_CF, title, subtitle, ylabel, ref, name):
    fig, axes = plt.subplots(4, 4, figsize=(14, 9), sharey=True,
                             gridspec_kw=dict(hspace=0.55, wspace=0.08, top=0.86))
    fig.suptitle(title, x=0.06, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.06, 0.918, subtitle, color="#555", fontsize=10.5)
    for ax, t in zip(axes.flat, tasks):
        m = task_C == t
        b_N = np.floor(rel_CF[m].ravel() / BIN).astype(int)
        v_N = value_CF[m].ravel()
        bins = np.unique(b_N)
        mean_B = np.array([v_N[b_N == b].mean() for b in bins])
        x_B = bins * BIN + BIN / 2
        ax.bar(x_B[bins < 0], mean_B[bins < 0], width=BIN * 0.8, color=VIDEO, label="conditioning video frame")
        ax.bar(x_B[bins >= 0], mean_B[bins >= 0], width=BIN * 0.8, color=ROLLOUT, label="rollout frame")
        ax.axhline(ref, color="#555", ls="--" if ref else "-", lw=0.8), ax.axvline(0, color="#999", lw=0.8)
        ax.set_title(t, loc="left", fontsize=10.5, fontweight="bold", pad=14)
        ax.text(0, 1.01, f"n = {m.sum()} decisions, {len(set(f['episode_C'][m]))} episodes", transform=ax.transAxes,
                ha="left", va="bottom", color="#555", fontsize=9)
        ax.grid(axis="y", color="#e6e6e6"), ax.set_axisbelow(True), ax.tick_params(colors="#555", length=0)
    fig.legend(*axes.flat[3].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.9, 0.985), frameon=False,
               ncol=2)
    fig.supxlabel("Frame index relative to rollout start (< 0 = conditioning video)", color="#555", fontsize=11, y=0.05)
    fig.supylabel(ylabel, color="#555", fontsize=11, x=0.075)
    fig.savefig(out / name, dpi=150, bbox_inches="tight")


sub = f"MME-VLA on RoboMME, decisions with a full 32-frame memory, {BIN}-frame bins, every time a frame sat in memory;\n"
grid(attn_CF, "Raw attention each frame receives, by task", sub + "dashed line = equal share (1)",
     "Attention share (1 = equal share)", 1, "frame_attn_task.png")
grid(z_CF, "Position-normalised attention each frame receives, by task",
     sub + "z = (attention - slot mean) / slot std, pooled over tasks (0 = average for the slot it sat in)",
     "Position-normalised attention (z-score)", 0, "frame_attnnorm_task.png")
grid(top_CF * 8.0, "Top-4 position-normalised attention picks per frame, by task",
     sub + "pick rate x 8; dashed line = equal share (picked as often as a random 4 of 32)",
     "Top-4 pick rate (1 = equal share)", 1, "frame_attnnorm_top4_task.png")
