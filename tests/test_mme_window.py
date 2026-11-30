"""Dims: F memory frames, T tokens per frame, D embedding width."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.mme_window import WindowPolicy, last_frame_indices, mask_memory


def test_last_frames_are_contiguous_and_include_current():
    buffer = SimpleNamespace(num_views=1)
    assert last_frame_indices(buffer, 100, 512, 16) == list(range(69, 101))
    assert last_frame_indices(buffer, 3, 512, 16) == [0, 1, 2, 3]


def test_mask_tracks_absolute_frame_without_changing_embeddings():
    for current in (101, 120, 131, 132):
        indices = last_frame_indices(SimpleNamespace(num_views=1), current, 512, 16)
        inputs = {"static_image_emb": np.repeat(indices, 16)[:, None],
                  "static_pos_emb": np.repeat(indices, 16)[:, None].astype(float),
                  "static_mask": np.ones(512, dtype=bool)}
        before = {k: v.copy() for k, v in inputs.items()}
        result = mask_memory(inputs, indices, 16, 100, current)
        assert np.array_equal(result["static_pos_emb"], before["static_pos_emb"])
        assert np.array_equal(result["static_image_emb"], before["static_image_emb"])
        assert np.array_equal(result["static_mask"], np.repeat(np.array(indices) != 100, 16))
        assert before["static_mask"].all()


def test_mask_preserves_short_history_padding_and_rejects_current():
    inputs = {"static_mask": np.r_[np.ones(48, bool), np.zeros(464, bool)]}
    result = mask_memory(inputs, [0, 1, 2], 16, 1, 2)
    assert result["static_mask"].sum() == 32
    assert not result["static_mask"][48:].any()
    with pytest.raises(ValueError, match="historical"):
        mask_memory(inputs, [0, 1, 2], 16, 2, 2)


def test_reset_reinstalls_sampler_and_positions_are_not_renumbered():
    class Teacher:
        config = SimpleNamespace(representation_type="perceptual", budget=512, token_per_image=16,
                                 num_views=1, use_pos_emb=True,
                                 perceptual_memory=SimpleNamespace(type="frame_sampling"))
        metadata = {}

        def reset(self):
            self.mem_buffer = SimpleNamespace(num_views=1)

    teacher = Teacher()
    wrapper = WindowPolicy(teacher)
    first = teacher.mem_buffer
    wrapper.reset()
    assert teacher.mem_buffer is not first
    assert teacher.mem_buffer.get_frame_sampling_indices(100, 512, 16) == list(range(69, 101))


def test_long_video_keeps_absolute_time_when_encoding_only_last_32_frames():
    class Teacher:
        config = SimpleNamespace(representation_type="perceptual", budget=512, token_per_image=16,
                                 num_views=1, use_pos_emb=True,
                                 perceptual_memory=SimpleNamespace(type="frame_sampling"))
        metadata = {}

        def reset(self):
            self.step_idx = -1
            self.mem_buffer = SimpleNamespace(num_views=1, _history_feats={})

        def add_buffer(self, obs):
            for image in obs["images"]:
                self.step_idx += 1
                assert image.item() == self.step_idx
                self.mem_buffer._history_feats[self.step_idx] = image

    teacher = Teacher()
    wrapper = WindowPolicy(teacher)
    wrapper.add_buffer({"images": np.arange(101).reshape(-1, 1), "state": np.zeros((101, 8))})
    assert teacher.step_idx == 100
    assert list(teacher.mem_buffer._history_feats) == list(range(69, 101))
    wrapper.add_buffer({"images": np.array([[101]]), "state": np.zeros((1, 8))})
    assert list(teacher.mem_buffer._history_feats) == list(range(70, 102))


def test_branch_buffer_can_start_at_an_absolute_frame_offset():
    class Teacher:
        config = SimpleNamespace(representation_type="perceptual", budget=512, token_per_image=16,
                                 num_views=1, use_pos_emb=True,
                                 perceptual_memory=SimpleNamespace(type="frame_sampling"))

        def reset(self):
            self.step_idx = -1
            self.mem_buffer = SimpleNamespace(num_views=1, _history_feats={})

        def add_buffer(self, obs):
            for image in obs["images"]:
                self.step_idx += 1
                assert image.item() == self.step_idx
                self.mem_buffer._history_feats[self.step_idx] = image

    teacher = Teacher()
    wrapper = WindowPolicy(teacher)
    wrapper.add_buffer({"frame_start": 70, "images": np.arange(70, 102)[:, None], "state": np.zeros((32, 8))})
    assert teacher.step_idx == 101
    assert list(teacher.mem_buffer._history_feats) == list(range(70, 102))


def test_infer_with_real_jax_pairing_and_mask(monkeypatch):
    import sys
    import types
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    class Teacher:
        config = SimpleNamespace(representation_type="perceptual", budget=512, token_per_image=16,
                                 num_views=1, use_pos_emb=True,
                                 perceptual_memory=SimpleNamespace(type="frame_sampling"))
        _sample_kwargs = {}

        def reset(self):
            self.step_idx = 101
            self.mem_buffer = SimpleNamespace(num_views=1, _history_feats={})

        def _prepare_history(self, obs):
            indices = self.mem_buffer.get_frame_sampling_indices(self.step_idx, 512, 16)
            return {**obs, "static_image_emb": np.repeat(indices, 16)[:, None],
                    "static_pos_emb": np.repeat(indices, 16)[:, None].astype(np.float32),
                    "static_mask": np.ones(512, bool)}

        def _input_transform(self, obs):
            return {"state": obs["observation/state"],
                    **{k: v for k, v in obs.items() if k.startswith("static_")}}

        def _sample_actions(self, key, obs):
            score = jnp.where(obs.static_mask, obs.static_image_emb[..., 0], 0).sum()
            return jax.random.normal(key, (1, 20, 8)) + score

        def _output_transform(self, output):
            return {"actions": output["actions"]}

    module = types.ModuleType("mme_vla_suite.models.integration.history_observation")
    module.HistAugObservation = SimpleNamespace(from_dict=lambda data: SimpleNamespace(**data))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    wrapper = WindowPolicy(Teacher())
    obs = {"observation/state": np.zeros(8), "sample_seed": 4_000_000_000}
    control = wrapper.infer({**obs, "drop_frame": -1})
    masked = wrapper.infer({**obs, "drop_frame": 80})
    assert control["actions"].shape == (20, 8)
    assert np.array_equal(control["memory_frames"], np.arange(70, 102))
    assert control["memory_mask"].sum() == 512
    assert masked["memory_mask"].sum() == 496
    assert np.allclose(control["actions"] - masked["actions"], 80 * 16)


def test_reset_releases_old_buffer_without_waiting_for_cyclic_gc():
    import weakref

    class Buffer:
        num_views = 1

    class Teacher:
        config = SimpleNamespace(representation_type="perceptual", budget=512, token_per_image=16,
                                 num_views=1, use_pos_emb=True,
                                 perceptual_memory=SimpleNamespace(type="frame_sampling"))

        def reset(self):
            self.mem_buffer = Buffer()

    wrapper = WindowPolicy(Teacher())
    previous = weakref.ref(wrapper.policy.mem_buffer)
    wrapper.reset()
    assert previous() is None
