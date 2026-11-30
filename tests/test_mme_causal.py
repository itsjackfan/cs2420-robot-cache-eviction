"""Dims: F observation frames, A joint action dimensions."""
import numpy as np
import pytest
from functools import partial

from src.mme_causal import candidates, rollout, compare

# These tests exercise per-step replay/masking; native chunk execution is tested in test_mme_chunks.py.
rollout = partial(rollout, n_action_steps=1)
compare = partial(compare, n_action_steps=1)


class Client:
    def __init__(self):
        self.calls = []

    def reset(self):
        self.current = -1

    def add_buffer(self, obs):
        self.current = obs.get("frame_start", self.current + 1) + len(obs["images"]) - 1

    def infer(self, obs):
        self.calls.append((self.current, obs["drop_frame"], obs["sample_seed"]))
        return {"actions": np.zeros((16, 8)), "memory_frames": np.arange(max(0, self.current - 31), self.current + 1)}


class Env:
    def __init__(self, drift=False):
        self.drift = drift
        self.closed = False

    def obs(self, indices):
        return {"front_rgb_list": [np.full((2, 2, 3), f, np.uint8) for f in indices],
                "wrist_rgb_list": [np.zeros((2, 2, 3), np.uint8) for _ in indices],
                "joint_state_list": [np.full(7, f + self.drift, np.float32) for f in indices],
                "gripper_state_list": [np.zeros(2, np.float32) for _ in indices]}

    def reset(self):
        self.step_idx = 0
        return self.obs(range(4)), {"task_goal": ["goal"]}

    def step(self, action):
        self.step_idx += 1
        done = self.step_idx == 45
        return self.obs([3 + self.step_idx]), 0, done, False, {"status": "success" if done else "ongoing"}

    def close(self):
        self.closed = True


class Builder:
    def __init__(self):
        self.envs = []

    def make_env_for_episode(self, e):
        env = Env()
        self.envs.append(env)
        return env


def test_select_every_tenth_observation_at_age_one_not_every_tenth_step():
    base = rollout(Builder(), 0, Client(), seed=7)
    assert candidates(base, every=10) == [(8, 10), (18, 20), (28, 30), (38, 40)]


def test_replay_prefix_then_pair_noise_and_continue_past_window_exit():
    builder, client = Builder(), Client()
    base = rollout(builder, 0, client, seed=7)
    client.calls.clear()
    control, masked = compare(builder, 0, client, base, step=8, frame=10, seed=123)
    assert control["score"] == masked["score"] == 1
    n = 45 - 8
    assert len(client.calls) == 2 * n
    a, b = client.calls[:n], client.calls[n:]
    assert [x[2] for x in a] == [x[2] for x in b]
    assert all(x[1] == -1 for x in a)
    assert all(x[1] == 10 for x in b)
    assert b[0][0] == 11 and b[-1][0] > 10 + 31
    assert all(env.closed for env in builder.envs)


def test_replay_mismatch_is_rejected_and_env_closed():
    builder, client = Builder(), Client()
    base = rollout(builder, 0, client, seed=7)
    builder.make_env_for_episode = lambda e: Env(drift=True)
    with pytest.raises(ValueError, match="replay"):
        compare(builder, 0, client, base, step=8, frame=10, seed=123)


def test_masked_continuation_can_change_task_success():
    class SensitiveClient(Client):
        def infer(self, obs):
            result = super().infer(obs)
            if obs["drop_frame"] in result["memory_frames"]:
                result["actions"][0, 0] = 1
            return result

    class SensitiveEnv(Env):
        def reset(self):
            self.harmed = False
            return super().reset()

        def step(self, action):
            self.harmed |= bool(action[0])
            obs, reward, done, truncated, info = super().step(action)
            if done and self.harmed:
                info["status"] = "fail"
            return obs, reward, done, truncated, info

    builder, client = Builder(), SensitiveClient()
    builder.make_env_for_episode = lambda e: SensitiveEnv()
    base = rollout(builder, 0, client, seed=7)
    control, masked = compare(builder, 0, client, base, step=8, frame=10, seed=123)
    assert control["score"] == 1 and masked["score"] == 0
    assert masked["masked_calls"] == 31


def test_frame_selection_with_multiple_observations_per_decision():
    base = {"current": np.array([7, 12, 26, 37])}
    assert candidates(base) == [(1, 10), (2, 20), (3, 30)]


def test_block_selection_waits_until_whole_block_is_historical():
    assert candidates({"current": np.array([7, 12, 26, 37])}, block=5) == [(2, 10), (2, 20), (3, 30)]
    base = rollout(Builder(), 0, Client(), seed=7)
    assert candidates(base, every=10, block=5) == [(12, 10), (22, 20), (32, 30), (42, 40)]


def test_block_branch_sends_block_and_counts_calls_with_any_overlap():
    class BlockClient(Client):
        def infer(self, obs):
            self.blocks.append(obs["drop_block"])
            return super().infer(obs)

    builder, client = Builder(), BlockClient()
    client.blocks = []
    base = rollout(builder, 0, client, seed=7)
    client.blocks.clear()
    control, masked = compare(builder, 0, client, base, step=12, frame=10, seed=123, block=5)
    assert client.blocks == [1] * 33 + [5] * 33
    assert control["masked_calls"] == 0 and masked["masked_calls"] == 31
    with pytest.raises(ValueError, match="historical"):
        compare(builder, 0, client, base, step=8, frame=10, seed=123, block=5)


def test_continuation_restores_environment_seed_independently_of_sampling_seed():
    class RandomEnv(Env):
        def reset(self):
            self.drift = np.random.random()
            return super().reset()

    builder, client = Builder(), Client()
    builder.make_env_for_episode = lambda e: RandomEnv()
    base = rollout(builder, 0, client, seed=7)
    control, masked = compare(builder, 0, client, base, step=8, frame=10, seed=123)
    assert control["env_seed"] == masked["env_seed"] == 7
    assert np.array_equal(control["digest"], base["digest"])


def test_cli_saves_paired_outcomes_and_resumes_across_server_ports(tmp_path, monkeypatch):
    import sys
    import types
    from src.mme_causal import main

    class MetaClient(Client):
        def __init__(self, host, port):
            super().__init__()

        def get_server_metadata(self):
            return dict(memory_window=32, memory_sampling="last_frames", temporal_positions="absolute_frame_index")

    builder = Builder()
    for name, key, value in (("openpi_client.websocket_client_policy", "MMEVLAWebsocketClientPolicy", MetaClient),
                             ("robomme.env_record_wrapper", "BenchmarkEnvBuilder", lambda **kw: builder)):
        module = types.ModuleType(name)
        setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    argv = ["mme_causal", "--out", str(tmp_path), "--task", "BinFill", "--episodes", "1", "--n-action-steps", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    files = sorted((tmp_path / "BinFill_test_e0").glob("frame*.npz"))
    assert [f.stem for f in files] == [f"frame{f}_seed0" for f in (10, 20, 30, 40)]
    with np.load(files[0]) as result:
        assert result["age"] == 1 and result["step"] == 8
        assert result["control_score"] == result["masked_score"] == 1
        assert result["success_delta"] == 0
        assert result["masked_masked_calls"] == 31
    n = len(builder.envs)
    assert n == 9 and all(env.closed for env in builder.envs)
    monkeypatch.setattr(sys, "argv", argv + ["--port", "9001"])
    main()
    assert len(builder.envs) == n


def test_replay_encodes_only_the_branch_window_and_new_observations():
    class RecordingClient(Client):
        def __init__(self):
            super().__init__()
            self.packets = []

        def add_buffer(self, obs):
            self.packets.append((obs.get("frame_start"), len(obs["images"])))
            super().add_buffer(obs)

    builder, client = Builder(), RecordingClient()
    base = rollout(builder, 0, client, seed=7)
    client.packets.clear()
    compare(builder, 0, client, base, step=38, frame=40, seed=123)
    expected = [(10, 32), *[(f, 1) for f in range(42, 48)]]
    assert client.packets == expected * 2
