import glob, numpy as np
from pathlib import Path
O = "/n/holylabs/ydu_lab/Lab/jfan425/cs2420-rce/train-gan/robomme-causal-frame-attr-"
runs = {"mme-random": O + "mme-vla", "mme-attnnorm": O + "mme-vla-attnnorm", "mme-multi": O + "mme-vla-multi",
        "octo": O + "octo-w4_*", "rt1x": O + "rt1x-w15_*"}
rng = np.random.default_rng(0)

def within(y, x, g, n_perm=5000):
    """Task-demeaned difference in mean y (x=1 minus x=0), only tasks with both groups; stratified permutation p."""
    keep = np.zeros(len(y), bool)
    for t in np.unique(g):
        m = g == t
        if 0 < x[m].sum() < m.sum(): keep |= m
    y, x, g = y[keep], x[keep], g[keep]
    if not x.any(): return None
    yd = y.copy()
    for t in np.unique(g): yd[g == t] -= y[g == t].mean()
    stat = lambda xx: yd[xx == 1].mean() - yd[xx == 0].mean()
    obs = stat(x)
    perm = np.array([stat(np.concatenate([rng.permutation(x[g == t]) for t in np.unique(g)])) for _ in range(n_perm)])
    yd_sorted = np.concatenate([yd[g == t] for t in np.unique(g)])
    return obs, np.mean(np.abs(perm) >= abs(obs)), len(np.unique(g)), int(x.sum()), int((1 - x).sum())

for name, pat in runs.items():
    mse, ctrl_fail, flip, task = [], [], [], []
    for p in sorted(q for d in glob.glob(pat) for q in Path(d).glob("causal/*.npz")):
        f = np.load(p); t = p.stem.rsplit("_e", 1)[0]; std = f["action_std"]
        full = {(br, s): i for i, (br, s, fr) in enumerate(zip(f["branch"], f["seed"], f["frame"])) if fr == -1}
        for i in np.flatnonzero(f["frame"] >= 0):
            j = full[(f["branch"][i], f["seed"][i])]
            mse.append(float((((f["action"][i] - f["action"][j]) / std) ** 2).mean()))
            ctrl_fail.append(int(f["score"][j] == 0)); flip.append(int(f["score"][i] != f["score"][j])); task.append(t)
    y = np.log10(np.array(mse) + 1e-6); g = np.array(task)
    print(f"## {name}  (pairs {len(y)}; y = log10(MSE + 1e-6), task-demeaned)")
    for label, x in (("control fail vs succ", np.array(ctrl_fail)), ("outcome flips vs not", np.array(flip))):
        r = within(y, x, g)
        if r is None: print(f"  {label}: no task has both groups"); continue
        d, p, nt, n1, n0 = r
        print(f"  {label}: diff {d:+.3f} log10 units (x{10**d:.2f}), perm p {p:.4f}, tasks {nt}, n {n1} vs {n0}")
