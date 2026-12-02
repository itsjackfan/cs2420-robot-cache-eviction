import glob, numpy as np
from collections import defaultdict
VIDEO_TASKS = {"VideoUnmask", "VideoUnmaskSwap", "VideoPlaceButton", "VideoPlaceOrder", "VideoRepick", "MoveCube", "InsertPeg", "PatternLock", "RouteStick"}
SLOT_ATTN = np.array([2.146, 1.846, 1.548, 1.341, 1.239, 1.081, 0.981, 0.938, 1.002, 0.808, 0.688, 0.65, 0.651, 0.588,
                      0.542, 0.5, 0.526, 0.478, 0.445, 0.433, 0.485, 0.573, 0.517, 0.527, 0.573, 0.836, 1.104, 1.211,
                      1.582, 2.177, 2.288, 1.695])
K = 8
stats = {r: defaultdict(list) for r in ("attn_norm", "attn", "recent", "random")}
slot_hist = {r: np.zeros(32) for r in stats}
calls = 0
for p in sorted(glob.glob("/n/holylabs/ydu_lab/Lab/jfan425/cs2420-rce/train-gan/robomme-large-attr/rollouts/*/*.npz")):
    task = p.split("/")[-2]
    f = np.load(p, allow_pickle=True)
    valid_CF, frames_CF, step_C, start = f["mem_valid"], f["mem_frames"], f["step_idx"], int(f["exec_start_idx"])
    attn_CF = f["mem_attn"].astype(np.float32).mean(1).reshape(len(valid_CF), 32, -1).sum(-1)
    for c in np.flatnonzero(valid_CF.all(1)):
        calls += 1
        share = attn_CF[c] / attn_CF[c].sum() * 32
        score = {"attn_norm": share / SLOT_ATTN, "attn": share, "recent": np.arange(32.0),
                 "random": np.random.default_rng(c).random(32)}
        for r, s in score.items():
            kept = np.argsort(-s, kind="stable")[:K]
            fr = frames_CF[c][kept]
            slot_hist[r][kept] += 1
            stats[r]["video_frac"].append(np.mean(fr < start))
            stats[r]["video_frac_vt"].append(np.mean(fr < start)) if task in VIDEO_TASKS and start > 0 else None
            stats[r]["newest4"].append(np.mean(kept >= 28))
            stats[r]["oldest4"].append(np.mean(kept < 4))
            stats[r]["middle"].append(np.mean((kept >= 4) & (kept < 28)))
            stats[r]["age_med"].append(np.median(step_C[c] - fr))
            stats[r]["span"].append((kept.max() - kept.min()) / 31)
print(f"full-memory calls {calls}; keep {K} of 32")
print("rule        video-frames(all) video-frames(video tasks) newest4 oldest4 middle(4-27) median-age span")
for r, s in stats.items():
    print(f"{r:10s} " + "  ".join(f"{np.mean(s[k]):.2f}" for k in ("video_frac", "video_frac_vt", "newest4", "oldest4", "middle", "age_med", "span")))
print("memory share of video frames (all slots), video tasks:", end=" ")
for r in ("attn_norm", "attn"):
    h = slot_hist[r] / slot_hist[r].sum()
    print(f"\n{r} kept share per slot (oldest->newest): " + " ".join(f"{x:.2f}" for x in h))
