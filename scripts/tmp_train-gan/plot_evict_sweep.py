"""teacher-evict-sweep plots: success vs memory frames evicted every call (all tasks; split by conditioning video) and
the keep-k Pareto curves. Wilson 95% intervals; no eviction = robomme-large-attr.
-> <out>/evict_curve.png, <out>/evict_curve_by_video.png, <out>/keep_pareto.png.
Usage: python plot_evict_sweep.py <exp dir (cs2420-rce/train-gan)> <out dir>."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_evict import outcomes, wilson

VIDEO = {"VideoUnmask", "VideoUnmaskSwap", "VideoPlaceButton", "VideoPlaceOrder", "VideoRepick", "MoveCube", "InsertPeg",
         "PatternLock", "RouteStick"}
ALL_N = (4, 8, 12, 16, 20, 24, 28)
EVICT = (("evict most-attended", "teacher-evict-top", "#2a78d6", ALL_N), ("evict random", "teacher-evict-rand", "#eb6834", ALL_N),
         ("evict newest", "teacher-evict-recent", "#3a9a5b", (4, 8)),
         ("evict top position-normalised attention", "teacher-evict-attnnorm", "#8a4fc4", (4, 8)))
KEEP = (("position-normalised attention", "teacher-keep-attnnorm", "#8a4fc4"), ("raw attention", "teacher-keep-attn", "#2a78d6"),
        ("most recent", "teacher-keep-recent", "#3a9a5b"), ("evenly spaced", "teacher-keep-uniform", "#b8860b"),
        ("random", "teacher-keep-random", "#eb6834"))


def point(o, keep=lambda t: True):
    v = [s for (t, _), s in o.items() if keep(t)]
    return (*wilson(sum(v), len(v)), len(v))


def curve(ax, xs, pts, **kw):
    ax.errorbar(xs, [p[0] for p in pts], [[p[0] - p[1] for p in pts], [p[2] - p[0] for p in pts]], marker="o", capsize=3, **kw)


def evict_axes(ax, exp, none, keep, title):
    b = point(none, keep)
    for label, run, c, ns in EVICT:
        pts = [point(outcomes(exp, f"{run}{n}"), keep) for n in ns]
        curve(ax, [0, *ns], [b, *pts], color=c, label=label, ls="-" if len(ns) > 2 else "--")
    ax.set_title(title)
    ax.set_xlabel("memory frames evicted every call (of 32)")
    ax.set_xticks([0, *ALL_N])
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)


def main(exp, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    none = outcomes(exp, "robomme-large-attr")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    evict_axes(ax, exp, none, lambda t: True, "MME-VLA closed-loop eviction, RoboMME (16 tasks)")
    ax.set_ylabel("success rate (95% Wilson CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8)
    fig.savefig(out / "evict_curve.png", dpi=160, bbox_inches="tight")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    evict_axes(axes[0], exp, none, lambda t: t in VIDEO, "with video demonstration (9 tasks)")
    evict_axes(axes[1], exp, none, lambda t: t not in VIDEO, "without video demonstration (7 tasks)")
    axes[0].set_ylabel("success rate (95% Wilson CI)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.0, -0.15), ncol=4, fontsize=8)
    fig.suptitle("MME-VLA closed-loop eviction on RoboMME, split by conditioning video")
    fig.savefig(out / "evict_curve_by_video.png", dpi=160, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    b = point(none)
    for label, run, c in KEEP:
        ks = (1, 2, 4, 8, 16)
        curve(ax, [*ks, 32], [*(point(outcomes(exp, f"{run}{k}")) for k in ks), b], color=c, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("memory frames kept every call (of 32)")
    ax.set_ylabel("success rate (95% Wilson CI)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.set_title("MME-VLA keep-only-k memory, RoboMME (16 tasks)")
    ax.legend(title="frames kept by", fontsize=8)
    fig.savefig(out / "keep_pareto.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main(*sys.argv[1:])
