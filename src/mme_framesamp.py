"""Default MME-VLA FrameSamp counterfactuals. Dims: F sampled frames, T image tokens/frame, D embedding width.
Full-history features and absolute positional embeddings are retained; only sampled target keys are masked.
"""
import numpy as np

from src.mme_window import WindowPolicy, mask_memory


class FrameSampPolicy(WindowPolicy):
    @property
    def metadata(self):
        return {**super().metadata, "memory_sampling": FrameSampExperiment.name}

    def reset(self):
        self.policy.reset()

    def add_buffer(self, obs):
        if int(obs.get("frame_start", self.policy.step_idx + 1)) != self.policy.step_idx + 1:
            raise ValueError("FrameSamp requires consecutive history packets starting at frame zero")
        self.policy.add_buffer(obs)

    def prepare(self, obs):
        inputs = self.policy._prepare_history(dict(obs))
        c = self.policy.config
        indices = self.policy.mem_buffer.get_frame_sampling_indices(self.policy.step_idx, c.budget, c.token_per_image)
        inputs = mask_memory(inputs, indices, c.token_per_image, obs.get("drop_frame", -1), self.policy.step_idx,
                             obs.get("drop_block", 1))
        return inputs, indices


class FrameSampExperiment:
    name = "uniform_history"

    @staticmethod
    def indices(current):
        return list(range(current + 1)) if current < 32 else np.linspace(0, current, 32, dtype=np.int32).tolist()

    @staticmethod
    def send(client, new, n_seen, exec_start):
        for offset in range(0, len(new), 32):
            chunk = new[offset:offset + 32]
            client.add_buffer({"images": np.stack([x[0] for x in chunk])[:, None],
                               "state": np.stack([x[2] for x in chunk]), "add_buffer": True,
                               "exec_start_idx": exec_start, "frame_start": n_seen - len(new) + offset})

    @staticmethod
    def candidates(base, every, block=1):
        first, seen, selected = int(base["current"][0]), set(), []
        for step, (current, sampled) in enumerate(zip(base["current"], base["memory_frames"])):
            if "decision" in base and not base["decision"][step]:
                continue
            for frame in sampled:
                anchor = int(frame) - int(frame) % every
                if first <= anchor and frame - anchor < block and anchor + block <= current and anchor not in seen:
                    selected.append((step, anchor))
                    seen.add(anchor)
        return selected


if __name__ == "__main__":
    from src.mme_causal import main
    main(memory=FrameSampExperiment())
