"""Dims: P action chunk, A joint action dimensions."""
import numpy as np
import pytest

from src import mme_causal as causal
from src.mme_framesamp import FrameSampExperiment
from test_mme_causal import Builder, Client


class ChunkClient(Client):
    def __init__(self, memory=None):
        super().__init__()
        self.memory = memory
        self.packets = []

    def add_buffer(self, obs):
        self.packets.append((obs["frame_start"], len(obs["images"])))
        super().add_buffer(obs)

    def infer(self, obs):
        result = super().infer(obs)
        result["actions"] = np.repeat(np.arange(20)[:, None], 8, axis=1).astype(float)
        if self.memory:
            result["memory_frames"] = self.memory.indices(self.current)
        return result


@pytest.mark.parametrize("memory", [None, FrameSampExperiment()])
def test_native_chunk_executes_first_16_actions_and_flushes_all_observations(memory):
    builder, client = Builder(), ChunkClient(memory)
    executed = []
    make = builder.make_env_for_episode

    def make_env(e):
        env = make(e)
        step = env.step

        def record(action):
            executed.append(action.copy())
            return step(action)

        env.step = record
        return env

    builder.make_env_for_episode = make_env
    result = causal.rollout(builder, 0, client, seed=7, memory=memory)
    assert np.array_equal(np.asarray(executed)[:, 0], [*range(16), *range(16), *range(13)])
    assert [c[0] for c in client.calls] == [3, 19, 35]
    assert client.packets == [(0, 4), (4, 16), (20, 16)]
    assert np.flatnonzero(result["decision"]).tolist() == [0, 16, 32]
    select = causal.candidates if memory is None else memory.candidates
    assert select(result, 10) == [(16, 10), (32, 20), (32, 30)]
    assert result["n_action_steps"] == 16


@pytest.mark.parametrize("memory", [None, FrameSampExperiment()])
def test_branch_replays_prefix_and_preserves_native_decisions_in_both_arms(memory):
    builder, client = Builder(), ChunkClient(memory)
    base = causal.rollout(builder, 0, client, seed=7, memory=memory)
    client.calls.clear()
    control, masked = causal.compare(builder, 0, client, base, 16, 10, seed=123, memory=memory)
    assert [c[0] for c in client.calls] == [19, 35, 19, 35]
    assert [c[2] for c in client.calls[:2]] == [c[2] for c in client.calls[2:]]
    assert masked["masked_calls"] == 2
    assert np.array_equal(control["actions"], base["actions"])
    assert all(env.closed for env in builder.envs)
    with pytest.raises(ValueError, match="boundary"):
        causal.compare(builder, 0, client, base, 8, 10, seed=123, memory=memory)


def test_frame_expiry_is_checked_at_later_native_inferences():
    builder, client = Builder(), ChunkClient()
    base = causal.rollout(builder, 0, client, seed=7)
    _, masked = causal.compare(builder, 0, client, base, 16, 0, seed=123)
    assert masked["masked_calls"] == 1


def test_chunk_stops_immediately_on_terminal_transition():
    builder, client = Builder(), ChunkClient()
    result = causal.rollout(builder, 0, client, seed=7)
    assert len(result["actions"]) == 45
    assert len(client.calls) == 3


def test_old_single_action_results_are_rejected_for_native_continuation():
    builder, client = Builder(), ChunkClient()
    old = causal.rollout(builder, 0, client, seed=7, n_action_steps=1)
    with pytest.raises(ValueError, match="execution horizon"):
        causal.compare(builder, 0, client, old, 16, 10, seed=123)


def test_native_cli_candidates_and_resume_configuration(tmp_path, monkeypatch):
    import json
    import sys
    import types

    class MetaClient(ChunkClient):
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
    argv = ["mme_causal", "--out", str(tmp_path), "--task", "BinFill", "--episodes", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    causal.main()
    assert json.loads((tmp_path / "config.json").read_text())["n_action_steps"] == 16
    files = sorted((tmp_path / "BinFill_test_e0").glob("frame*.npz"))
    assert [p.stem for p in files] == [f"frame{f}_seed0" for f in (10, 20, 30)]
    with np.load(files[0]) as p:
        assert int(p["step"]) == 16 and int(p["age"]) == 9
        assert int(p["control_n_action_steps"]) == int(p["masked_n_action_steps"]) == 16
    n = len(builder.envs)
    causal.main()
    assert len(builder.envs) == n
    monkeypatch.setattr(sys, "argv", argv + ["--n-action-steps", "1"])
    with pytest.raises(ValueError, match="different configuration"):
        causal.main()
