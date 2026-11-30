"""robomme-causal-frame-attr: aggregate paired continuations (src/causal.py) per model.
Unit = (task, episode, branch, removed frame), averaged over its paired seeds. delta success = full - removed (> 0: the
frame helped); delta action = mean |a_removed - a_full| / action std over the chunk at the branch (same seed);
RT-1-X adds argmax flip rate and KL(full || removed) over the 7 used action tokens.
Arms (MME-VLA select=attn_norm / multi): units grouped by arm name; per-arm summary, delta vs removed-frame attn.
Usage: python analyze_causal.py <out.md> <model>=<glob of run dirs> ..."""
from collections import defaultdict
from pathlib import Path
import glob
import sys

import numpy as np


def spearmanr(x, y):
    """Average ranks for ties (most delta-success units are 0); NaN if either side is constant."""
    def rank(v):
        _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inv]
    rx, ry = rank(x), rank(y)
    return (np.corrcoef(rx, ry)[0, 1] if rx.std() > 0 and ry.std() > 0 else np.nan,)


def units(pattern):
    """-> {name: [unit]}, per-task full-arm success, error rate, replay errors."""
    out, base, errors, replay = defaultdict(list), defaultdict(list), [], []
    for path in sorted(p for d in glob.glob(pattern) for p in Path(d).glob("causal/*.npz")):
        f, task = np.load(path), path.stem.rsplit("_e", 1)[0]
        errors += list(f["error"])
        replay += list(f["replay_err"])
        full = {(b, s): i for i, (b, s, fr) in enumerate(zip(f["branch"], f["seed"], f["frame"])) if fr == -1}
        base[task] += [f["score"][i] for i in full.values()]
        group = defaultdict(list)
        for i in np.flatnonzero(f["frame"] >= 0):
            j = full[(f["branch"][i], f["seed"][i])]
            row = dict(dsucc=f["score"][j] - f["score"][i],
                       dact=np.abs((f["action"][i] - f["action"][j]) / f["action_std"]).mean())
            if f["logits"].shape[1]:
                lf, lr = (f["logits"][k, 1:8].astype(np.float64) for k in (j, i))
                pf, pr = (np.exp(l - l.max(-1, keepdims=True)) for l in (lf, lr))
                pf, pr = pf / pf.sum(-1, keepdims=True), pr / pr.sum(-1, keepdims=True)
                row |= dict(flip=(lf.argmax(-1) != lr.argmax(-1)).mean(),
                            kl=(pf * (np.log(pf + 1e-12) - np.log(pr + 1e-12))).sum(-1).mean())
            group[(f["branch"][i], f["arm"][i] if "arm" in f else "", f["frame"][i])].append((row, i))
        for rows in group.values():
            i = rows[0][1]
            u = {k: np.mean([r[k] for r, _ in rows]) for k in rows[0][0]}
            out[task].append(u | dict(age=f["age"][i], video=f["video"][i], slot=f["slot"][i], n=len(rows),
                                      arm=str(f["arm"][i]) if "arm" in f else "frame",
                                      attn=f["attn"][i] if "attn" in f else np.nan))
    return out, base, np.array(errors), np.array(replay)


def stat(x):
    x = np.asarray(x, float)
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return f"{x.mean():.4f} +- {se:.4f} (t {x.mean() / se:.2f}, n {len(x)})" if se > 0 else f"{x.mean():.4f} (n {len(x)})"


def report(name, pattern):
    per_task, base, errors, replay = units(pattern)
    us = [u for v in per_task.values() for u in v]
    if not us:
        return [f"## {name}", "", f"no results under {pattern}", ""]
    col = lambda k, xs=us: np.array([u[k] for u in xs], float)
    lines = [f"## {name}", "", f"{len(per_task)} tasks, {len(us)} (branch, frame) units, seeds per unit {int(col('n').mean())}",
             f"full-arm success {np.mean([s for v in base.values() for s in v]):.3f}; env error rate {errors.mean():.3f}; "
             f"replay exact {np.mean(replay == 0):.3f} (max err {replay.max():.2e})", ""]
    lines += [f"- delta success, pooled units: {stat(col('dsucc'))}",
              f"- delta success, mean of task means: {np.mean([col('dsucc', v).mean() for v in per_task.values()]):.4f}",
              f"- units with delta success != 0: {np.mean(col('dsucc') != 0):.3f}; > 0: {np.mean(col('dsucc') > 0):.3f}",
              f"- delta action (normalized): {stat(col('dact'))}; median {np.median(col('dact')):.4f}, "
              f"p90 {np.quantile(col('dact'), 0.9):.4f}"]
    if "flip" in us[0]:
        lines += [f"- argmax flip rate: {stat(col('flip'))}", f"- KL(full || removed): {stat(col('kl'))}"]
    slots = sorted(set(col("slot").astype(int)))
    lines += [f"- delta action per slot (oldest -> newest past): "
              f"{[round(float(col('dact')[col('slot') == s].mean()), 4) for s in slots]}",
              f"- Spearman delta action vs age {spearmanr(col('dact'), col('age'))[0]:.2f}; "
              f"delta success vs age {spearmanr(col('dsucc'), col('age'))[0]:.2f}; "
              f"delta success vs delta action {spearmanr(col('dsucc'), col('dact'))[0]:.2f}",
              f"- video frames: delta action {col('dact')[col('video') > 0].mean():.4f} vs execution "
              f"{col('dact')[col('video') == 0].mean():.4f} (video share {col('video').mean():.3f})", "",
              f"- Spearman vs removed-frame distance-normalised attention: delta action "
              f"{spearmanr(col('dact'), col('attn'))[0]:.2f}, delta success {spearmanr(col('dsucc'), col('attn'))[0]:.2f}",
              "", "Per arm (delta success, delta action, mean removed attn, units):", ""]
    for arm in sorted({u["arm"] for u in us}):
        v = [u for u in us if u["arm"] == arm]
        lines.append(f"- {arm}: {stat(col('dsucc', v))}; {stat(col('dact', v))}; {col('attn', v).mean():.2f}; {len(v)}")
    lines += ["", "Per task (full-arm success, delta success, delta action, units):", ""]
    for task, v in per_task.items():
        lines.append(f"- {task}: {np.mean(base[task]):.2f}, {col('dsucc', v).mean():+.3f}, {col('dact', v).mean():.4f}, {len(v)}")
    return lines + [""]


if __name__ == "__main__":
    lines = ["# robomme-causal-frame-attr: raw numbers", ""]
    for arg in sys.argv[2:]:
        lines += report(*arg.split("=", 1))
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[1]).write_text("\n".join(lines))
    print("\n".join(lines))
