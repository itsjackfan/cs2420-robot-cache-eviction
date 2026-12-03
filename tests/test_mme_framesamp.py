"""Dims: F sampled frames, T tokens per frame, D embedding width."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.mme_framesamp import FrameSampExperiment, FrameSampPolicy
from test_mme_causal import Builder, Client, compare, rollout


class Teacher:
    config = SimpleNamespace(representation_type="perceptual", budget=512, token_per_image=16, num_views=1,
                             use_pos_emb=True, perceptual_memory=SimpleNamespace(type="frame_sampling"))
    metadata = {}

    def reset(self):
        self.step_idx = -1
        self.mem_buffer = SimpleNamespace(num_views=1, _history_feats={},
                                         get_frame_sampling_indices=lambda step, budget, tokens:
                                         FrameSampExperiment().indices(step))

    def add_buffer(self, obs):
        for image in obs["images"]:
            self.step_idx += 1
            self.mem_buffer._history_feats[self.step_idx] = image

    def _prepare_history(self, obs):
        frames = self.mem_buffer.get_frame_sampling_indices(self.step_idx, 512, 16)
        return {**obs, "static_pos_emb": np.repeat(frames, 16)[:, None],
                "static_mask": np.r_[np.ones(len(frames) * 16, bool), np.zeros((32 - len(frames)) * 16, bool)]}


def test_policy_keeps_full_history_and_upstream_sampler_with_absolute_positions():
    teacher = Teacher()
    policy = FrameSampPolicy(teacher)
    sampler = teacher.mem_buffer.get_frame_sampling_indices
    policy.add_buffer({"images": np.arange(101)[:, None], "state": np.zeros((101, 8)), "frame_start": 0})
    assert teacher.step_idx == 100 and len(teacher.mem_buffer._history_feats) == 101
    assert teacher.mem_buffer.get_frame_sampling_indices is sampler
    inputs, frames = policy.prepare({"drop_frame": 0})
    assert frames == np.linspace(0, 100, 32, dtype=np.int32).tolist()
    assert np.array_equal(inputs["static_pos_emb"][:, 0], np.repeat(frames, 16))
    assert not inputs["static_mask"][:16].any() and inputs["static_mask"][16:].all()
    policy.reset()
    assert teacher.step_idx == -1 and not teacher.mem_buffer._history_feats
    with pytest.raises(ValueError, match="consecutive"):
        policy.add_buffer({"images": np.array([[100]]), "state": np.zeros((1, 8)), "frame_start": 100})


def test_candidate_waits_for_first_historical_sample_and_skips_unsampled_frames():
    memory = FrameSampExperiment()
    base = {"current": np.array([0, 101, 102, 103]),
            "memory_frames": np.array([[0, -1, -1], [0, 10, 101], [0, 20, 102], [0, 10, 103]])}
    assert memory.candidates(base, 10) == [(1, 0), (1, 10), (2, 20)]


def test_block_candidate_waits_for_whole_block_and_any_sampled_frame_in_it():
    memory = FrameSampExperiment()
    base = {"current": np.array([0, 101, 102, 105]),
            "memory_frames": np.array([[0, -1, -1], [0, 12, 101], [0, 100, 102], [0, 103, 105]])}
    assert memory.candidates(base, 10, 5) == [(1, 0), (1, 10), (3, 100)]


def test_block_masks_every_sampled_frame_in_span_and_nothing_without_drop():
    policy = FrameSampPolicy(Teacher())
    policy.add_buffer({"images": np.arange(31)[:, None], "state": np.zeros((31, 8)), "frame_start": 0})
    inputs, frames = policy.prepare({"drop_frame": 10, "drop_block": 5})
    assert np.array_equal(inputs["static_mask"].reshape(32, 16)[:31].all(1), ~np.isin(frames, range(10, 15)))
    assert not inputs["static_mask"][31 * 16:].any()
    inputs, _ = policy.prepare({"drop_frame": -1, "drop_block": 5})
    assert inputs["static_mask"].sum() == 31 * 16
    with pytest.raises(ValueError, match="historical"):
        policy.prepare({"drop_frame": 28, "drop_block": 5})


def test_initial_video_is_encoded_in_bounded_packets_without_truncation():
    packets = []
    client = SimpleNamespace(add_buffer=packets.append)
    front, state = np.zeros((2, 2, 3), np.uint8), np.zeros(8, np.float32)
    FrameSampExperiment.send(client, [(front, front, state)] * 101, 101, 100)
    assert [(p["frame_start"], len(p["images"])) for p in packets] == [(0, 32), (32, 32), (64, 32), (96, 5)]
    assert all(p["exec_start_idx"] == 100 for p in packets)


class SamplingClient(Client):
    def reset(self):
        super().reset()
        self.buffer_frames = []

    def add_buffer(self, obs):
        start = obs["frame_start"]
        assert start == self.current + 1
        assert len(obs["images"]) <= 32
        self.buffer_frames.extend(range(start, start + len(obs["images"])))
        super().add_buffer(obs)

    def infer(self, obs):
        assert self.buffer_frames == list(range(self.current + 1))
        result = super().infer(obs)
        result["memory_frames"] = np.asarray(FrameSampExperiment().indices(self.current))
        return result


def test_paired_rollouts_reconstruct_entire_history_and_allow_old_frame():
    memory, builder, client = FrameSampExperiment(), Builder(), SamplingClient()
    base = rollout(builder, 0, client, seed=7, memory=memory)
    assert base["memory_frames"].shape == (45, 32)
    assert base["memory_frames"][0, 4] == -1
    client.calls.clear()
    control, masked = compare(builder, 0, client, base, step=38, frame=0, seed=123, memory=memory)
    assert control["score"] == masked["score"] == 1
    assert masked["masked_calls"] == 7
    assert [x[2] for x in client.calls[:7]] == [x[2] for x in client.calls[7:]]


def test_frame_can_reenter_uniform_sample_and_is_masked_again():
    policy = FrameSampPolicy(Teacher())
    policy.add_buffer({"images": np.arange(41)[:, None], "state": np.zeros((41, 8)), "frame_start": 0})
    dropped = 10
    hits = []
    for f in range(40, 80):
        if f > 40:
            policy.add_buffer({"images": np.array([[f]]), "state": np.zeros((1, 8)), "frame_start": f})
        inputs, frames = policy.prepare({"drop_frame": dropped})
        hits.append(dropped in frames)
        assert inputs["static_mask"].sum() == 512 - 16 * (dropped in frames)
    assert any(hits) and not all(hits)
    first_absent = hits.index(False)
    assert any(hits[:first_absent]) and any(hits[first_absent + 1:])
