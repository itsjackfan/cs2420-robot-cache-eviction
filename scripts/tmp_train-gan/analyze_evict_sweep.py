"""teacher-evict-sweep: MME-VLA closed-loop success vs memory frames (queue_evict.sh). Threshold: success vs n evicted
(most-attended / random); Pareto: success vs k kept per selection rule. No eviction = robomme-large-attr (32 kept).
Success over all logged episodes per config, Wilson 95% interval. -> <out>/evict_sweep.png, <out>/evict_sweep.md.
Usage: python analyze_evict_sweep.py <exp dir (cs2420-rce/train-gan)> <out dir>."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_evict import outcomes, wilson

EVICT_N = [4, 8, 12, 16, 20, 24, 28]
KEEP_K = [1, 2, 4, 8, 16]
EVICT = {"most-attended": "teacher-evict-top", "random": "teacher-evict-rand", "newest": "teacher-evict-recent",
         "position-normalised attention": "teacher-evict-attnnorm"}
KEEP = {"attn_norm": "teacher-keep-attnnorm", "attn": "teacher-keep-attn", "recent": "teacher-keep-recent",
        "uniform": "teacher-keep-uniform", "random": "teacher-keep-random"}


def point(exp, run):
    o = list(outcomes(exp, run).values())
    return (*wilson(sum(o), len(o)), len(o)) if o else (np.nan, np.nan, np.nan, 0)


def main(exp, out):
    exp, out = Path(exp), Path(out)
    base = point(exp, "robomme-large-attr")
    curves = {f"evict {a}": {32 - n: point(exp, f"{r}{n}") for n in EVICT_N} for a, r in EVICT.items()}
    curves |= {f"keep {a}": {k: point(exp, f"{r}{k}") for k in KEEP_K} for a, r in KEEP.items()}
    lines = ["# teacher-evict-sweep: raw numbers", "", f"no eviction (32 kept): {base[0]:.3f} (n {base[3]})", "",
             "Success by frames kept (n episodes):", ""]
    for name, c in curves.items():
        lines.append(f"- {name}: " + ", ".join(f"{k}: {p:.3f} (n {n})" for k, (p, _, _, n) in sorted(c.items())))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, prefix in zip(axes, ("evict", "keep")):
        for name, c in curves.items():
            if not name.startswith(prefix):
                continue
            ks = sorted(c)
            p = np.array([c[k][0] for k in ks])
            err = np.array([[c[k][0] - c[k][1], c[k][2] - c[k][0]] for k in ks]).T
            ax.errorbar(ks + [32], list(p) + [base[0]], np.concatenate([err, [[base[0] - base[1]], [base[2] - base[0]]]], 1),
                        marker="o", capsize=3, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("memory frames kept (of 32)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("success rate")
    axes[0].set_title("threshold: evict n frames every call")
    axes[1].set_title("Pareto: keep only k frames every call")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "evict_sweep.png", dpi=150, bbox_inches="tight")
    (out / "evict_sweep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
