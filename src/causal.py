"""robomme-causal-frame-attr (train.loop for train=causal; no training): paired-continuation frame attribution, as
shape-rl's Q(s_t, a) branches with frames in place of tokens. Per episode of train.task: one base rollout; at
train.branches random decisions, a random subset of train.frames past frames in the window; continuations from the same
simulator state (replay of the base rollout's actions) with no frame removed (frame -1) and with each frame removed
(its tokens evicted as attention keys whenever it is in the window if train.persist, else at the branch decision only),
train.rollouts paired seeds each (same seed = same sampling noise in every arm of a branch).
run_dir/causal/<task>_e<episode>.npz, one row per continuation: branch, step (env step of the branch), frame (absolute
index incl. conditioning video, -1 = none), seed, score, error, steps, replay_err (max |state - base state| at the
branch; 0 = exact replay), age (current frame - frame), video, slot (last window slot holding the frame, -1 = none),
window [O], action [P, A] (chunk at the branch), logits [K, U] f16 (RT-1-X action tokens at the branch; K = 0 for Octo);
plus action_std [A] (the policy's action normalizer).
Dims: O window slots, P executed chunk, A action (7), K action tokens, U token vocab, T env steps."""
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch

from src.data.robomme import TASKS, frames, to_env


def episode(builder, e, policy, cfg, replay_TA=(), drop=(), seed=0):
    """One rollout of episode e: replay_TA env actions first, then the policy. -> score, error, steps, actions [T, A]
    (env actions), decisions [(step, window [O], current state [S])], first (the first policy decision), n_video."""
    O, stride, n_exec = cfg.data.obs_horizon, cfg.data.task.obs_stride, cfg.eval.n_action_steps
    env = builder.make_env_for_episode(e)
    obs, info = env.reset()
    lang = info["task_goal"][0]
    policy.reset()
    new = frames(obs)
    history = deque(enumerate(new), maxlen=stride * (O - 1) + 1)
    out = dict(actions=[], decisions=[], first=None, n_video=len(new) - 1)
    n_seen, steps, calls, done = len(new), 0, 0, False
    while not done:
        if steps < len(replay_TA):
            chunk = replay_TA[steps:steps + n_exec]
        else:
            idx_O = np.clip(len(history) - 1 - stride * np.arange(O - 1, -1, -1), 0, None)
            window_O = np.array([history[i][0] for i in idx_O])
            batch = {k: torch.from_numpy(np.stack([history[i][1][k] for i in idx_O]))[None].to(policy.device)
                     for k in ("state", "image")}
            masked = cfg.train.persist or out["first"] is None
            drop_O = torch.from_numpy(np.isin(window_O, drop) & masked)
            action_PA, logits = policy.act({**batch, "lang": [lang]}, drop_O, seed * 100_000 + calls)
            action_PA = action_PA[0, :n_exec].cpu().numpy()
            state_S = history[idx_O[-1]][1]["state"]
            if out["first"] is None:
                out["first"] = dict(step=steps, window=window_O, state=state_S, action=action_PA,
                                    logits=np.zeros((0, 0)) if logits is None else logits[0].float().cpu().numpy())
            out["decisions"].append((steps, window_O, state_S))
            chunk = [to_env(a) for a in action_PA]
            calls += 1
        for a in chunk:
            obs, _, terminated, truncated, info = env.step(a)
            out["actions"].append(a)
            steps += 1
            done = info.get("status") == "error" or bool(terminated) or bool(truncated)
            if done:
                break
            new = frames(obs)
            history.extend(zip(range(n_seen, n_seen + len(new)), new))
            n_seen += len(new)
    env.close()
    out.update(score=float(info.get("status") == "success"), error=float(info.get("status") == "error"), steps=steps,
               actions=np.stack(out["actions"]))
    return out


def attribute(cfg, policy, train_set, test_set, logger, evaluate):
    from robomme.env_record_wrapper import BenchmarkEnvBuilder
    policy.eval()
    T = cfg.train
    out = Path(cfg.run_dir) / "causal"
    out.mkdir(parents=True, exist_ok=True)
    builder = BenchmarkEnvBuilder(env_id=T.task, dataset=T.split, action_space="ee_pose", gui_render=False,
                                  max_steps=cfg.eval.max_steps)
    for e in range(T.episodes):
        path = out / f"{T.task}_e{e}.npz"
        if path.exists():
            continue
        base = episode(builder, e, policy, cfg)
        base_state = {s: state_S for s, _, state_S in base["decisions"]}
        cands = [(s, w) for s, w, _ in base["decisions"] if (w != w[-1]).any()]
        rng = np.random.default_rng([cfg.seed, TASKS.index(T.task), e])
        rows = defaultdict(list)
        for b, i in enumerate(rng.choice(len(cands), min(T.branches, len(cands)), replace=False)):
            s, window_O = cands[i]
            past = np.unique(window_O[window_O != window_O[-1]])
            for f in [-1, *rng.choice(past, min(T.frames, len(past)), replace=False)]:
                for m in range(T.rollouts):
                    c = episode(builder, e, policy, cfg, base["actions"][:s], [f], (e * T.branches + b) * T.rollouts + m)
                    first = c["first"]
                    held = np.flatnonzero(window_O == f)
                    row = dict(branch=b, step=s, frame=f, seed=m, score=c["score"], error=c["error"], steps=c["steps"],
                               replay_err=np.abs(first["state"] - base_state[s]).max(),
                               age=window_O[-1] - f if f >= 0 else 0, video=0 <= f < base["n_video"],
                               slot=held[-1] if len(held) else -1, window=window_O, action=first["action"],
                               logits=first["logits"].astype(np.float16))
                    for k, v in row.items():
                        rows[k].append(v)
                    print(f"{T.task} e{e} b{b} step {s} frame {f} seed {m}: score {c['score']:.0f} "
                          f"steps {c['steps']} replay_err {row['replay_err']:.2e}", flush=True)
        np.savez(path, **{k: np.stack(v) for k, v in rows.items()}, base_score=base["score"],
                 action_std=policy.action_std_A.cpu().numpy())
    return 0
