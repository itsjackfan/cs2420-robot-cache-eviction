import glob, numpy as np
from pathlib import Path
from collections import defaultdict
from scipy.stats import mannwhitneyu
O = "/n/holylabs/ydu_lab/Lab/jfan425/cs2420-rce/train-gan/robomme-causal-frame-attr-"
runs = {"mme-random": O + "mme-vla", "mme-attnnorm": O + "mme-vla-attnnorm", "mme-multi": O + "mme-vla-multi",
        "octo": O + "octo-w4_*", "rt1x": O + "rt1x-w15_*"}
se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
m = lambda x: np.mean(x) if x else np.nan
for name, pat in runs.items():
    b = defaultdict(list); task = defaultdict(lambda: defaultdict(list)); arm = defaultdict(lambda: defaultdict(list))
    for p in sorted(q for d in glob.glob(pat) for q in Path(d).glob("causal/*.npz")):
        f = np.load(p); t = p.stem.rsplit("_e", 1)[0]; std = f["action_std"]
        full = {(br, s): i for i, (br, s, fr) in enumerate(zip(f["branch"], f["seed"], f["frame"])) if fr == -1}
        for i in np.flatnonzero(f["frame"] >= 0):
            j = full[(f["branch"][i], f["seed"][i])]
            mse = float((((f["action"][i] - f["action"][j]) / std) ** 2).mean())
            k = "succ" if f["score"][j] > 0 else "fail"
            b[k].append(mse); task[t][k].append(mse)
            if "arm" in f: arm[str(f["arm"][i])][k].append(mse)
    print(f"## {name}")
    for k in ("succ", "fail"):
        x = b[k]; print(f"  control {k}: n {len(x)}  mean MSE {m(x):.4f} +- {se(x):.4f}  median {np.median(x) if x else np.nan:.5f}  frac>0 {np.mean(np.array(x) > 1e-8) if x else np.nan:.2f}")
    if len(b["succ"]) > 1 and len(b["fail"]) > 1:
        print(f"  Mann-Whitney p {mannwhitneyu(b['succ'], b['fail']).pvalue:.3g}")
    if len(arm) > 1:
        for a, v in sorted(arm.items()): print(f"  arm {a:8s} succ {m(v['succ']):.4f} (n {len(v['succ'])})  fail {m(v['fail']):.4f} (n {len(v['fail'])})")
    for t, v in sorted(task.items()):
        print(f"  {t:17s} succ {m(v['succ']):.4f} (n {len(v['succ']):3d})  fail {m(v['fail']):.4f} (n {len(v['fail']):3d})")
