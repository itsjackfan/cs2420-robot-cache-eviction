"""MME-VLA paired continuations. Dims: F absolute observation frames, A joint action dimensions.
Frames 0, 10, ... are selected after execution starts; a branch starts at the first decision where each is historical.
Replay rebuilds the environment and memory, checks observation histories, then masks frames f..f+block-1 until expiry.
The baseline executes 16 actions per prediction; interventions start only at those native inference boundaries.
"""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np


def unpack(obs):
    return [(np.asarray(front), np.asarray(wrist),
             np.concatenate([np.asarray(joint), np.asarray(grip)[:1]]).astype(np.float32))
            for front, wrist, joint, grip in zip(obs["front_rgb_list"], obs["wrist_rgb_list"],
                                               obs["joint_state_list"], obs["gripper_state_list"])]


def history_digest(history):
    digest = hashlib.sha256()
    for f, values in history:
        digest.update(np.asarray(f, dtype=np.int64).tobytes())
        for value in values:
            digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def candidates(base, every=10, block=1):
    first, seen, selected = int(base["current"][0]), set(), []
    for step, current in enumerate(base["current"]):
        if "decision" in base and not base["decision"][step]:
            continue
        for frame in range(max(first, int(current) - 31), int(current)):
            anchor = frame - frame % every
            if first <= anchor and frame - anchor < block and anchor + block <= current and anchor not in seen:
                selected.append((step, anchor))
                seen.add(anchor)
    return selected


def rollout(builder, episode, client, seed, replay=None, drop_frame=-1, expected=None, memory=None, block=1,
            n_action_steps=16):
    env_seed = int(expected["env_seed"]) if expected is not None else seed
    random.seed(env_seed)
    np.random.seed(env_seed)
    env = builder.make_env_for_episode(episode)
    actions, current, digests, sampled_frames, decisions = [], [], [], [], []
    start, infer_s, buffer_s, masked_calls = time.perf_counter(), 0.0, 0.0, 0
    try:
        obs, info = env.reset()
        client.reset()
        lang = info["task_goal"]
        lang = lang[0] if isinstance(lang, list) else lang
        new = unpack(obs)
        n_seen, exec_start = len(new), len(new) - 1
        history = deque(enumerate(new), maxlen=32)
        pending, plan = list(enumerate(new)), deque()
        done, buffer_ready = False, False
        while not done:
            f, (front, wrist, state) = history[-1]
            step, digest = len(actions), history_digest(history)
            current.append(f)
            digests.append(digest)
            decision = step % n_action_steps == 0
            decisions.append(decision)
            if expected is not None and step <= len(replay):
                if f != expected["current"][step] or digest != expected["digest"][step]:
                    raise ValueError(f"Observation replay mismatch at step {step}")
            if memory is not None and decision:
                tick = time.perf_counter()
                memory.send(client, [x[1] for x in pending], n_seen, exec_start)
                buffer_s += time.perf_counter() - tick
                pending.clear()
            if replay is not None and step < len(replay):
                action = replay[step]
                if decision:
                    pending.clear()
            elif plan:
                action = plan.popleft()
            else:
                if memory is None:
                    packet = pending if buffer_ready else list(history)
                    tick = time.perf_counter()
                    client.add_buffer({"images": np.stack([x[1][0] for x in packet])[:, None],
                                       "state": np.stack([x[1][2] for x in packet]), "add_buffer": True,
                                       "exec_start_idx": exec_start, "frame_start": packet[0][0]})
                    buffer_s += time.perf_counter() - tick
                    buffer_ready = True
                    pending.clear()
                sample_seed = int(np.random.SeedSequence([seed, episode, f]).generate_state(1)[0])
                tick = time.perf_counter()
                response = client.infer({"observation/image": front, "observation/wrist_image": wrist,
                                         "observation/state": state, "prompt": lang,
                                         "drop_frame": drop_frame, "drop_block": block,
                                         "sample_seed": sample_seed})
                infer_s += time.perf_counter() - tick
                memory_frames = np.asarray(response["memory_frames"])
                indices = np.arange(max(0, f - 31), f + 1) if memory is None else memory.indices(f)
                if not np.array_equal(memory_frames, indices):
                    raise ValueError("Server returned unexpected memory frame indices")
                dropped = np.isin(memory_frames, range(drop_frame, drop_frame + block))
                masked_calls += int(drop_frame >= 0 and dropped.any())
                chunk = np.asarray(response["actions"])[:n_action_steps]
                if len(chunk) != n_action_steps:
                    raise ValueError("Prediction is shorter than the execution horizon")
                plan.extend(chunk)
                action = plan.popleft()
            if memory is not None:
                indices = memory.indices(f)
                sampled_frames.append(np.pad(indices, (0, 32 - len(indices)), constant_values=-1))
            obs, _, terminated, truncated, info = env.step(action)
            actions.append(action.copy())
            done = bool(terminated) or bool(truncated) or info.get("status") == "error"
            if not done:
                new = unpack(obs)
                history.extend(zip(range(n_seen, n_seen + len(new)), new))
                pending.extend(zip(range(n_seen, n_seen + len(new)), new))
                n_seen += len(new)
        if replay is not None and len(actions) <= len(replay):
            raise ValueError("Episode ended during replay before the branch")
        result = dict(actions=np.asarray(actions), current=np.asarray(current), digest=np.asarray(digests),
                    score=int(info.get("status") == "success"), error=int(info.get("status") == "error"),
                    status=str(info.get("status", "unknown")), steps=len(actions), masked_calls=masked_calls,
                    infer_s=infer_s, buffer_s=buffer_s, wall_s=time.perf_counter() - start, env_seed=env_seed,
                    decision=np.asarray(decisions), n_action_steps=n_action_steps)
        if memory is not None:
            result["memory_frames"] = np.asarray(sampled_frames)
        return result
    finally:
        env.close()


def compare(builder, episode, client, base, step, frame, seed, memory=None, block=1, n_action_steps=16):
    if int(base.get("n_action_steps", 1)) != n_action_steps:
        raise ValueError("Base rollout has a different execution horizon")
    if step % n_action_steps != 0:
        raise ValueError("Branch must start at an inference boundary")
    prefix = base["actions"][:step]
    current = base["current"][step]
    indices = range(max(0, current - 31), current + 1) if memory is None else base["memory_frames"][step]
    if not (0 <= frame and frame + block <= current and np.isin(indices, range(frame, frame + block)).any()):
        raise ValueError("Selected frames must be historical and present in branch memory")
    control = rollout(builder, episode, client, seed, replay=prefix, expected=base, memory=memory,
                      n_action_steps=n_action_steps)
    masked = rollout(builder, episode, client, seed, replay=prefix, drop_frame=frame, expected=base, memory=memory,
                     block=block, n_action_steps=n_action_steps)
    return control, masked


def save(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def main(memory=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--rollouts", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=1300)
    parser.add_argument("--n-action-steps", type=int, default=16)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if (args.every < 1 or args.rollouts < 1 or args.episodes < 1 or args.n_action_steps < 1
            or not 1 <= args.block <= args.every):
        parser.error("every, rollouts and episodes must be positive; block must be in [1, every]")
    from openpi_client.websocket_client_policy import MMEVLAWebsocketClientPolicy
    from robomme.env_record_wrapper import BenchmarkEnvBuilder

    client = MMEVLAWebsocketClientPolicy(args.host, args.port)
    metadata = client.get_server_metadata()
    sampling = "last_frames" if memory is None else memory.name
    if (metadata.get("memory_window") != 32 or metadata.get("memory_sampling") != sampling
            or metadata.get("temporal_positions") != "absolute_frame_index"):
        raise ValueError(f"Connect to the {sampling} MME-VLA server")
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("host", "port")}
    provenance = json.loads(json.dumps({**settings, "out": str(args.out), "server": metadata}))
    config = args.out / "config.json"
    if config.exists() and json.loads(config.read_text()) != provenance:
        raise ValueError("Output directory belongs to a different configuration")
    config.write_text(json.dumps(provenance, indent=2))
    builder = BenchmarkEnvBuilder(env_id=args.task, dataset=args.split, action_space="joint_angle",
                                  gui_render=False, max_steps=args.max_steps)
    for e in range(args.episodes):
        root = args.out / f"{args.task}_{args.split}_e{e}"
        root.mkdir(exist_ok=True)
        path = root / "base.npz"
        if path.exists():
            with np.load(path) as saved:
                base = dict(saved)
        else:
            base = rollout(builder, e, client, args.seed, memory=memory, n_action_steps=args.n_action_steps)
            save(path, **base)
        selected = (candidates(base, args.every, args.block) if memory is None
                    else memory.candidates(base, args.every, args.block))
        for step, frame in selected:
            for m in range(args.rollouts):
                path = root / f"frame{frame}_seed{m}.npz"
                if path.exists():
                    continue
                seed = int(np.random.SeedSequence([args.seed, e, frame, m]).generate_state(1)[0])
                control, masked = compare(builder, e, client, base, step, frame, seed, memory=memory, block=args.block,
                                          n_action_steps=args.n_action_steps)
                row = dict(frame=frame, block=args.block, step=step, age=int(base["current"][step]) - frame, seed=seed,
                           success_delta=masked["score"] - control["score"])
                for arm, result in (("control", control), ("masked", masked)):
                    row.update({f"{arm}_{k}": v for k, v in result.items()})
                save(path, **row)
                print(f"{args.task} e{e} frame {frame}: {control['score']} -> {masked['score']}", flush=True)


if __name__ == "__main__":
    main()
