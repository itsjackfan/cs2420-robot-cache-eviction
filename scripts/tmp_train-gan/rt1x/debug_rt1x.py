"""Why does RT-1-X not move the arm on RoboMME? Open loop on held-out demo windows (no sim), raw action units:
pred = executed action (newest frame), demo = its label, hold = current eef pose (an action that keeps the arm still).
Reports per-dim error vs demo and vs hold, demo motion per step vs token bin width, and token accuracy on all valid steps.
Dims: B batch, O obs window (15), K action tokens (11), U vocab, A action (7).
Usage: OMP_NUM_THREADS=1 PYTHONPATH=. python debug_rt1x.py <run_dir> [windows per task]"""
from pathlib import Path
import sys

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.data import build_datasets
from src.policies.rt1x import LOW, SCALE_A, to_delta, tokenize

np.set_printoptions(precision=4, suppress=True)
torch.set_num_threads(1)

run_dir, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
cfg = OmegaConf.load(Path(run_dir) / "config.yaml")
policy = instantiate(cfg.policy)
policy.load_state_dict(torch.load(Path(run_dir) / "latest.pt", map_location="cpu", weights_only=False)["policy"])
policy.eval()
mean_A, std_A = policy.action_mean_A, policy.action_std_A
bin_A = (-2 * LOW[:7] / 511 / SCALE_A * torch.cat([std_A[:6], torch.ones(1)])).numpy()
print("action mean", mean_A.numpy(), "\naction std ", std_A.numpy(), "\nbin width  ", bin_A)

_, test = build_datasets(cfg, cfg.data.root)
pred, demo, hold, acc = [], [], [], []
for task in test.datasets:
    batch = [task[i] for i in np.linspace(0, len(task) - 1, n).astype(int)]
    b = {k: torch.from_numpy(np.stack([x[k] for x in batch])) for k in ("state", "image", "action", "action_valid")}
    b["lang"] = [x["lang"] for x in batch]
    with torch.no_grad():
        logits_BOKU = policy.action_logits(b)
        p = policy.predict_action(b)[:, 0].numpy()
    ok_BO = b["action_valid"]
    target_BOA = to_delta(b["action"], b["state"]) if policy.delta else b["action"]
    acc.append((logits_BOKU.argmax(-1) == tokenize(target_BOA, mean_A, std_A))[ok_BO].float().mean(0).numpy())
    s = b["state"][:, -1, :6].numpy().copy()
    s[:, 3] %= 2 * np.pi
    pred.append(p), demo.append(b["action"][:, -1].numpy()), hold.append(np.concatenate([s, b["action"][:, -1, 6:].numpy()], 1))
    print(f"{Path(task.path).stem:18s} demo {demo[-1][0]}\n{'':18s} pred {p[0]}\n{'':18s} hold {hold[-1][0]}")
pred, demo, hold = (np.concatenate(x) for x in (pred, demo, hold))
print("\n|pred - demo| ", np.abs(pred - demo).mean(0))
print("|hold - demo| ", np.abs(hold - demo).mean(0), "(keeping the current pose)")
print("|pred - hold| ", np.abs(pred - hold).mean(0))
print("demo motion / bin width (median per dim)", np.median(np.abs(demo - hold) / bin_A, 0)[:6])
print("token accuracy per action token (mode, xyz, rpy, gripper, base)", np.mean(acc, 0))
print("gripper sign agreement", (np.sign(pred[:, 6]) == np.sign(demo[:, 6])).mean())
