"""MME-VLA last-32 memory adapter. Dims: F frames, T image tokens/frame, D embedding width."""
from functools import partial
from types import SimpleNamespace
import time

import numpy as np


def last_frame_indices(buffer, step_idx, token_budget, token_per_image):
    size = token_budget // (token_per_image * buffer.num_views)
    return list(range(max(0, step_idx - size + 1), step_idx + 1))


def mask_memory(inputs, indices, tokens_per_frame, drop_frame, current, block=1):
    if drop_frame < 0:
        return inputs
    if drop_frame + block > current:
        raise ValueError("Only historical frames may be masked")
    mask = inputs["static_mask"].copy()
    for slot, frame in enumerate(indices):
        if drop_frame <= frame < drop_frame + block:
            mask[slot * tokens_per_frame:(slot + 1) * tokens_per_frame] = False
    return {**inputs, "static_mask": mask}


class WindowPolicy:
    def __init__(self, policy):
        self.policy = policy
        c = policy.config
        if (c.representation_type != "perceptual" or c.perceptual_memory.type != "frame_sampling"
                or c.budget != 512 or c.token_per_image != 16 or c.num_views != 1 or not c.use_pos_emb):
            raise ValueError("Expected FrameSamp with 32 x 16 tokens, one view, and positional embeddings")
        self.reset()

    @property
    def metadata(self):
        return {**self.policy.metadata, "memory_window": 32, "memory_sampling": "last_frames",
                "temporal_positions": "absolute_frame_index", "action_space": "joint_angle"}

    def reset(self):
        self.policy.reset()
        buffer = self.policy.mem_buffer
        buffer.get_frame_sampling_indices = partial(last_frame_indices, SimpleNamespace(num_views=buffer.num_views))

    def add_buffer(self, obs):
        start = int(obs.get("frame_start", self.policy.step_idx + 1))
        if self.policy.mem_buffer._history_feats and start != self.policy.step_idx + 1:
            raise ValueError("Memory packets must contain consecutive observation frames")
        skip = max(0, len(obs["images"]) - 32)
        self.policy.step_idx = start + skip - 1
        if skip:
            obs = {**obs, "images": obs["images"][skip:], "state": obs["state"][skip:]}
        self.policy.add_buffer(obs)
        history = self.policy.mem_buffer._history_feats
        for frame in list(history):
            if frame < self.policy.step_idx - 31:
                del history[frame]

    def prepare(self, obs):
        inputs = self.policy._prepare_history(dict(obs))
        c = self.policy.config
        indices = last_frame_indices(self.policy.mem_buffer, self.policy.step_idx, c.budget, c.token_per_image)
        inputs = mask_memory(inputs, indices, c.token_per_image, obs.get("drop_frame", -1), self.policy.step_idx,
                             obs.get("drop_block", 1))
        return inputs, indices

    def infer(self, obs):
        import jax
        import jax.numpy as jnp
        from mme_vla_suite.models.integration.history_observation import HistAugObservation

        start = time.perf_counter()
        inputs, indices = self.prepare(obs)
        inputs.pop("drop_frame", None)
        inputs.pop("drop_block", None)
        seed = inputs.pop("sample_seed")
        inputs = self.policy._input_transform(inputs)
        observation = HistAugObservation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], inputs))
        actions = self.policy._sample_actions(jax.random.key(int(seed)), observation, **self.policy._sample_kwargs)
        outputs = jax.tree.map(lambda x: np.asarray(x[0]), {"state": observation.state, "actions": actions})
        outputs = self.policy._output_transform(outputs)
        outputs.update(memory_frames=np.asarray(indices, dtype=np.int64),
                       memory_mask=np.asarray(inputs["static_mask"]), infer_time_ms=(time.perf_counter() - start) * 1000)
        return outputs
