"""MME-VLA websocket policy adapters.
Dims:
B: batch.
O: observation frames.
V: views.
H: image height.
W: image width.
C: RGB channels.
S: state dimensions.
P: action horizon.
A: action dimensions.
"""
import numpy as np
import torch

from src.policies.baseline import Policy


class MMEVLAPolicy(Policy):
    action_space = "joint_angle"
    memory_sampling = None

    def __init__(self, host="localhost", port=8000, action_horizon=16):
        super().__init__()
        from openpi_client.websocket_client_policy import MMEVLAWebsocketClientPolicy

        self.client = MMEVLAWebsocketClientPolicy(host, port)
        self.action_horizon = action_horizon
        self._next_frame = 0
        self._exec_start_idx = None
        metadata = self.client.get_server_metadata()
        if (metadata.get("memory_window") != 32 or metadata.get("memory_sampling") != self.memory_sampling
                or metadata.get("temporal_positions") != "absolute_frame_index"):
            raise ValueError(f"Connect to an MME-VLA server configured for {self.memory_sampling}")

    @property
    def device(self):
        return torch.device("cpu")

    def set_action_stats(self, mean_A, std_A):
        pass

    def reset(self):
        self.client.reset()
        self._next_frame = 0
        self._exec_start_idx = None

    def _buffer(self, obs):
        image_BOVHWC = obs["image"].detach().cpu().numpy()
        state_BOS = obs.get("state_joint", obs["state"]).detach().cpu().numpy()
        frame_O = np.asarray(obs["frame_indices"], dtype=np.int64)
        fresh_O = (frame_O >= self._next_frame) & np.r_[True, frame_O[1:] != frame_O[:-1]]
        if fresh_O.any():
            image_FHWC = image_BOVHWC[0, fresh_O, 0]
            state_FS = state_BOS[0, fresh_O]
            first = int(frame_O[fresh_O][0])
            if self._exec_start_idx is None:
                self._exec_start_idx = int(frame_O[-1])
            self.client.add_buffer({"images": image_FHWC[:, None], "state": state_FS, "add_buffer": True,
                                    "exec_start_idx": self._exec_start_idx, "frame_start": first})
            self._next_frame = int(frame_O[fresh_O][-1]) + 1
        return image_BOVHWC[0, -1], state_BOS[0, -1], obs["lang"][0]

    @torch.no_grad()
    def predict_action(self, obs):
        image_VHWC, state_S, lang = self._buffer(obs)
        response = self.client.infer({"observation/image": image_VHWC[0], "observation/wrist_image": image_VHWC[1],
                                      "observation/state": state_S, "prompt": lang, "sample_seed": 0})
        return torch.as_tensor(response["actions"], dtype=torch.float32)[None]

    def compute_loss(self, batch):
        raise NotImplementedError("MME-VLA is inference-only")


class FrameSampPolicy(MMEVLAPolicy):
    memory_sampling = "uniform_history"


class WindowPolicy(MMEVLAPolicy):
    memory_sampling = "last_frames"
