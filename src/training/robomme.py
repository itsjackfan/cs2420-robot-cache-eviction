"""RoboMME environment rollout and evaluation.
Dims:
O: observation horizon.
P: action horizon.
A: action dimensions.
F: video frames.
H: image height.
W: image width.
C: RGB channels.
S: state dimensions.
"""
from collections import defaultdict, deque
import time

import numpy as np
import torch

from src.data.robomme import frames, np_, to_env

def rollout(env, policy, cfg, record):
    """History keeps the frames the window can reach (stride * (O - 1) + 1), seeded at reset with the conditioning
    video + current frame, so windows match training samples."""
    O, stride = cfg.data.obs_horizon, cfg.data.task.obs_stride
    obs, info = env.reset()
    lang = info["task_goal"][0]
    policy.reset()
    new = frames(obs)
    history = deque(enumerate(new), maxlen=stride * (O - 1) + 1)
    next_frame = len(new)
    video_FHWC, infer_s, steps, done = [], 0.0, 0, False
    while not done:
        idx_O = np.clip(len(history) - 1 - stride * np.arange(O - 1, -1, -1), 0, None)
        batch = {k: torch.from_numpy(np.stack([history[i][1][k] for i in idx_O]))[None].to(policy.device)
                 for k in ("state", "image")}
        batch["frame_indices"] = np.asarray([history[i][0] for i in idx_O])
        if "state_joint" in history[-1][1]:
            batch["state_joint"] = torch.from_numpy(np.stack([history[i][1]["state_joint"] for i in idx_O]))[None]
        start = time.perf_counter()
        with torch.no_grad():
            action_PA = policy.predict_action({**batch, "lang": [lang]})[0, :cfg.eval.n_action_steps].cpu().numpy()
        infer_s += time.perf_counter() - start
        for action_A in action_PA:
            env_action = action_A if getattr(policy, "action_space", "ee_pose") == "joint_angle" else to_env(action_A)
            obs, _, terminated, truncated, info = env.step(env_action)
            steps += 1
            done = info.get("status") == "error" or bool(terminated) or bool(truncated)
            if done:
                break
            new = frames(obs)
            history.extend(zip(range(next_frame, next_frame + len(new)), new))
            next_frame += len(new)
            if record:
                video_FHWC.append(np_(obs["front_rgb_list"][-1]))
    print(f"episode end: status={info.get('status')} steps={steps} {info.get('error_message', '')}", flush=True)
    return dict(score=float(info.get("status") == "success"), error=float(info.get("status") == "error"),
                steps=steps, infer_s=infer_s,
                video_FHWC=np.stack(video_FHWC) if record and video_FHWC else None, policy_stats=policy.episode_stats())


def evaluate(policy, cfg, root):
    """-> {split}/robomme/<task>/mean_score, {split}/robomme/video,
    {split}/{mean_score,error_rate,mean_steps,control_hz,<policy stats>}.
    train = RoboMME train-split episodes (the training demos' seeds); test = official test episodes (50 per task)."""
    from robomme.env_record_wrapper import BenchmarkEnvBuilder
    was_training = policy.training
    policy.eval()
    results = defaultdict(list)  # (split, task) -> [episode]
    for task in cfg.eval.tasks:
        for split, n in (("train", cfg.eval.n_train), ("test", cfg.eval.n_test)):
            builder = BenchmarkEnvBuilder(env_id=task, dataset=split,
                                          action_space=getattr(policy, "action_space", "ee_pose"), gui_render=False,
                                          max_steps=cfg.eval.max_steps)
            for i in range(n):
                env = builder.make_env_for_episode(i)
                record = cfg.eval.video and not any(results[(split, t)] for t in cfg.eval.tasks)
                results[(split, task)].append(rollout(env, policy, cfg, record))
                env.close()
    policy.train(was_training)
    metrics = {}
    for split in ("train", "test"):
        split_eps = [e for (s, _), eps in results.items() if s == split for e in eps]
        if not split_eps:
            continue
        for (s, task), eps in results.items():
            if s == split:
                metrics[f"{split}/robomme/{task}/mean_score"] = float(np.mean([e["score"] for e in eps]))
        if split_eps[0]["video_FHWC"] is not None:
            metrics[f"{split}/robomme/video"] = split_eps[0]["video_FHWC"]
        metrics[f"{split}/mean_score"] = float(np.mean([e["score"] for e in split_eps]))
        metrics[f"{split}/error_rate"] = float(np.mean([e["error"] for e in split_eps]))  # env status "error" (IK fail)
        metrics[f"{split}/mean_steps"] = float(np.mean([e["steps"] for e in split_eps]))
        metrics[f"{split}/control_hz"] = sum(e["steps"] for e in split_eps) / sum(e["infer_s"] for e in split_eps)
        for k in split_eps[0]["policy_stats"]:
            metrics[f"{split}/{k}"] = float(np.mean([e["policy_stats"][k] for e in split_eps]))
    return metrics
