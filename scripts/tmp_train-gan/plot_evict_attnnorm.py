"""teacher-evict-attnnorm4 vs top-4 / random-4 / no eviction: closed-loop success, and where the top-4
position-normalised attention frames come from. Selection as deployed (mme_attr.patch frame_scores): attention share /
SLOT_ATTN, SLOT_ATTN = mean attention per slot. The attnnorm runs saved no rollouts, so (c, d) replay the rule offline
on the no-eviction memories (attn_calls.npz, full-memory checked calls); success compares episodes logged in all runs.
-> <out>/evict_attnnorm.png, <out>/evict_attnnorm_summary.md.
Dims: C policy calls, F memory frames (32), K evicted frames (4).
Usage: python plot_evict_attnnorm.py <out dir (frame-importance)>; progress.json under <out>/evict_progress/<run>/."""
from pathlib import Path
import glob
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

ARMS = {"no eviction": "robomme-large-attr", "evict 4 random": "teacher-evict-rand4",
        "evict top-4 attended": "teacher-evict-top4", "evict top-4 position-normalised": "teacher-evict-attnnorm4"}
COLORS = {"no eviction": "#52514e", "evict 4 random": "#eb6834", "evict top-4 attended": "#2a78d6",
          "evict top-4 position-normalised": "#8a4fc4"}
VIDEO, ROLLOUT, INK2, GRID = "#3f6fd8", "#b35c25", "#52514e", "#e4e3df"


def outcomes(root, run):
    out = {}
    for p in glob.glob(f"{root}/{run}/eval/*/robomme-large-attr/ckpt79999/seed7/progress.json"):
        for t, e in json.load(open(p)).items():
            out |= {(t, int(k)): v for k, v in e.items() if v in (True, False)}
    return out


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def main(out):
    out = Path(out)
    res = {a: outcomes(out / "evict_progress", r) for a, r in ARMS.items()}
    keys = sorted(set.intersection(*(set(r) for r in res.values())))
    tasks = sorted({t for t, _ in keys})
    succ = {a: np.array([res[a][k] for k in keys]) for a in ARMS}
    per_task = {a: {t: np.mean([res[a][k] for k in keys if k[0] == t]) for t in tasks} for a in ARMS}

    f = np.load(out / "attn_calls.npz")
    attn_CF, video_CF = f["attn_CF"], f["video_CF"]
    slot_attn_F = attn_CF.mean(0)
    top_norm_CF, top_raw_CF = (np.zeros(attn_CF.shape, bool) for _ in range(2))
    np.put_along_axis(top_norm_CF, np.argsort(-attn_CF / slot_attn_F, 1)[:, :4], True, 1)
    np.put_along_axis(top_raw_CF, np.argsort(-attn_CF, 1)[:, :4], True, 1)
    n = top_norm_CF.sum()
    video_F, rollout_F = (top_norm_CF & video_CF).sum(0) / n, (top_norm_CF & ~video_CF).sum(0) / n
    raw_F = top_raw_CF.sum(0) / n
    age_K = (f["step_C"][:, None] - f["frame_CF"])[top_norm_CF]
    rel_K = (f["frame_CF"] - f["exec_start_C"][:, None])[top_norm_CF]

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(20, 4), gridspec_kw={"width_ratios": [1.2, 2.2, 1.8, 1.3]})
    for i, arm in enumerate(ARMS):
        p, lo, hi = wilson(succ[arm].sum(), len(keys))
        a.bar(i, p, width=0.65, color=COLORS[arm], edgecolor="white", linewidth=2)
        a.errorbar(i, p, [[p - lo], [hi - p]], color=INK2, capsize=4, lw=1.2)
        a.text(i, hi + 0.02, f"{p:.0%}", ha="center", fontsize=9)
    a.set_xticks(range(len(ARMS)), ["no\neviction", "evict 4\nrandom", "evict top-4\nattended", "evict top-4\npos.-norm."],
                 fontsize=8)
    a.set_ylim(0, 1.05), a.set_ylabel("task success")
    a.set_title(f"(a) teacher success, {len(keys)} matched episodes", fontsize=10)

    order = sorted(tasks, key=lambda t: per_task["evict top-4 position-normalised"][t] - per_task["evict 4 random"][t])
    for arm, dx in zip(ARMS, (-0.27, -0.09, 0.09, 0.27)):
        b.scatter(np.arange(len(order)) + dx, [per_task[arm][t] for t in order], color=COLORS[arm], s=24, label=arm,
                  zorder=3)
    b.set_xticks(range(len(order)), order, rotation=45, ha="right", fontsize=8)
    b.set_ylabel("task success"), b.set_ylim(-0.05, 1.05), b.legend(frameon=False, fontsize=7.5, loc="lower right")
    b.set_title("(b) per task (sorted by pos.-norm. minus random)", fontsize=10)

    c.bar(np.arange(32), video_F, width=0.85, color=VIDEO, label="conditioning video frame")
    c.bar(np.arange(32), rollout_F, bottom=video_F, width=0.85, color=ROLLOUT, label="rollout frame")
    c.step(np.arange(33) - 0.5, np.append(raw_F, raw_F[-1]), where="post", color=COLORS["evict top-4 attended"], lw=1.2,
           label="top-4 attended (raw), for reference")
    c.axhline(1 / 32, color=INK2, lw=1, ls="--"), c.text(31, 1 / 32 + 0.003, "uniform", ha="right", fontsize=8, color=INK2)
    c.set_xlabel("memory slot (0 = oldest sampled frame, 31 = newest)"), c.set_ylabel("share of evicted top-4 frames")
    c.legend(frameon=False, fontsize=7.5, loc="upper center")
    c.set_title("(c) where top-4 pos.-norm. frames sit (offline replay)", fontsize=10)

    bins = np.arange(0, np.percentile(age_K, 99) + 32, 32)
    d.hist([age_K[rel_K < 0], age_K[rel_K >= 0]], bins=bins, stacked=True, color=[VIDEO, ROLLOUT], weights=
           [np.full((rel_K < 0).sum(), 1 / len(age_K)), np.full((rel_K >= 0).sum(), 1 / len(age_K))])
    d.set_xlabel("frame age at eviction (steps before current frame)"), d.set_ylabel("share of evicted top-4 frames")
    d.set_title("(d) how old the evicted frames are", fontsize=10)
    for ax in (a, b, c, d):
        ax.grid(axis="y", color=GRID, lw=0.8), ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "evict_attnnorm.png", dpi=180)

    lines = ["# teacher-evict-attnnorm4: raw numbers", "",
             f"{len(keys)} episodes logged in all four runs ({len(tasks)} tasks)", ""]
    lines += [f"- {arm}: {succ[arm].sum()}/{len(keys)} = {succ[arm].mean():.3f}" for arm in ARMS]
    lines += ["", "Per task (no eviction / random-4 / top-4 attended / top-4 pos.-norm.):", ""]
    lines += [f"- {t}: " + " / ".join(f"{per_task[arm][t]:.2f}" for arm in ARMS) for t in order]
    lines += ["", f"Top-4 pos.-norm. frames, offline replay on {len(attn_CF)} no-eviction full-memory calls:", "",
              f"- slot 0: {top_norm_CF[:, 0].mean() / 4 * 4:.3f} of calls; share in slot 0 {top_norm_CF[:, 0].sum() / n:.3f}, "
              f"newest 4 slots {top_norm_CF[:, 28:].sum() / n:.3f} (uniform 0.125), slots 1-27 {top_norm_CF[:, 1:28].sum() / n:.3f}",
              f"- conditioning-video frames: {(top_norm_CF & video_CF).sum() / n:.3f} (memory overall {video_CF.mean():.3f}); "
              f"median age {np.median(age_K):.0f} steps",
              f"- overlap with raw top-4: {(top_norm_CF & top_raw_CF).sum() / n:.3f}",
              f"- share per slot: {np.round(top_norm_CF.sum(0) / n, 3).tolist()}"]
    (out / "evict_attnnorm_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
