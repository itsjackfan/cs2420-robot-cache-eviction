"""RoboMME (ManiSkill, 16 memory tasks): raw HF H5 -> converted H5, windowed samples.
Converted file <task>.h5, one group per episode: front, wrist [N] JPEG bytes (256 px), state [N, S] f32
(eef xyz + rpy, gripper widths 2), action [N, A] f32 (absolute eef xyz + rpy, gripper +1 close / -1 open = LIBERO
convention; RoboMME's is the opposite), video [N] (conditioning-video frame), boundary [N] (subgoal keyframe);
attrs lang (task_goal[0], per episode), seed.
Dims:
O: observation horizon.
P: action horizon.
V: front and wrist views.
H: image height.
W: image width.
C: RGB channels.
S: state dimensions (8).
A: action dimensions (7).
N: episode length including conditioning video.
F: video frames."""

from pathlib import Path

import h5py
import numpy as np
import torch
from hydra.utils import instantiate
from torch.utils.data import ConcatDataset
from torch.utils.data import Dataset
from torchvision.io import decode_jpeg, encode_jpeg

from src.data import window

TASKS = ["BinFill", "PickXtimes", "SwingXtimes", "StopCube", "VideoUnmask", "VideoUnmaskSwap", "ButtonUnmask",
         "ButtonUnmaskSwap", "PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "MoveCube",
         "InsertPeg", "PatternLock", "RouteStick"]
JPEG_QUALITY = 95
np_ = lambda x: x.cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
by_index = lambda keys: sorted(keys, key=lambda k: int(k.split("_")[1]))


def encode(image_HWC):
    return encode_jpeg(torch.from_numpy(np.ascontiguousarray(image_HWC)).permute(2, 0, 1), quality=JPEG_QUALITY).numpy()


def decode(jpeg):
    return decode_jpeg(torch.from_numpy(jpeg)).permute(1, 2, 0).numpy()


def wrap_roll(action_NA):
    """Roll into [0, 2 pi): PatternLock / RouteStick store it on both sides of +-pi (others at ~+pi), which makes it
    bimodal under the z-score. The env takes the wrapped value (demos go up to 3.16)."""
    action_NA[..., 3] %= 2 * np.pi
    return action_NA


def to_delta(action_NA, state_NS):
    """Absolute eef action -> target minus current eef pose, rotations wrapped into [-pi, pi); gripper kept absolute."""
    d_N6 = action_NA[..., :6] - state_NS[..., :6]
    d_N6[..., 3:] = (d_N6[..., 3:] + np.pi) % (2 * np.pi) - np.pi
    return np.concatenate([d_N6, action_NA[..., 6:]], -1)


def motion_start(action_NA, state_NS, pos=5e-4, rot=2e-3):
    """First step whose label moves: position delta >= 0.5 mm, rotation delta >= 0.002 rad, or a gripper change.
    10 of 16 tasks open with ~8 idle labels, which made RT-1-X hold still at the start pose."""
    d_NA = to_delta(action_NA, state_NS)
    grip_N = action_NA[:, 6]
    moves_N = (np.linalg.norm(d_NA[:, :3], axis=1) >= pos) | (np.abs(d_NA[:, 3:6]).max(1) >= rot)
    moves_N |= np.r_[False, grip_N[1:] != grip_N[:-1]]
    return int(np.argmax(moves_N)) if moves_N.any() else len(moves_N)


def convert(src, dst):
    """Raw record_dataset_<task>.h5 (one group per timestep, uncompressed, with depth) -> converted file (above)."""
    jpegs = h5py.vlen_dtype(np.uint8)
    with h5py.File(src) as fi, h5py.File(dst, "w") as fo:
        for e in by_index(fi):
            ts = [fi[e][k] for k in by_index(k for k in fi[e] if k.startswith("timestep_"))]
            g = fo.create_group(e)
            g.attrs["lang"], g.attrs["seed"] = fi[e]["setup/task_goal"][0].decode(), int(fi[e]["setup/seed"][()])
            for view in ("front", "wrist"):
                ds = g.create_dataset(view, (len(ts),), dtype=jpegs)
                for i, t in enumerate(ts):
                    ds[i] = encode(t[f"obs/{view}_rgb"][()])
            g["state"] = np.stack([np.concatenate([t["obs/eef_state"][()], t["obs/gripper_state"][()]]) for t in ts]).astype(np.float32)
            action_NA = np.stack([t["action/eef_action"][()] for t in ts]).astype(np.float32)
            action_NA[:, 6] *= -1
            g["action"] = action_NA
            g["video"] = np.array([bool(t["info/is_video_demo"][()]) for t in ts])
            g["boundary"] = np.array([bool(t["info/is_subgoal_boundary"][()]) for t in ts])


class RoboMMETask(Dataset):
    """One converted task file. Samples at execution steps t only (no loss on the conditioning video); the obs window
    ends at t with stride obs_stride and may reach into the video (first frame repeated); the action window starts at
    t - action_offset (last action repeated; offset O - 1 at stride 1 = one action per obs frame, as RT-1).
    skip_idle_start: samples and labels start at the demo's first moving step (motion_start), not its first execution step.
    -> state [O, S] f32, image [O, V, H, W, C] u8, action [P, A] f32, action_valid [P] bool (False before the first
    labeled step or on video frames), lang str."""

    def __init__(self, path, demos, obs_horizon, action_horizon, obs_stride=1, action_offset=0, skip_idle_start=False):
        self.path, self.demos, self.O, self.P, self.stride = path, demos, obs_horizon, action_horizon, obs_stride
        self.offset, self.index = action_offset, []
        with h5py.File(path) as f:
            self.lang = {d: f[d].attrs["lang"] for d in demos}
            for d in demos:
                exe = np.flatnonzero(~f[d]["video"][:])
                m = motion_start(f[d]["action"][:][exe], f[d]["state"][:][exe]) if skip_idle_start else 0
                self.index += [(d, int(t), len(f[d]["action"]), int(exe[min(m, len(exe) - 1)])) for t in exe[m:]]

    @staticmethod
    def demos_in(path):
        with h5py.File(path) as f:
            return by_index(f)

    def actions(self):
        with h5py.File(self.path) as f:
            return wrap_roll(np.concatenate([f[d]["action"][:][~f[d]["video"][:]] for d in self.demos]))

    def deltas(self):
        with h5py.File(self.path) as f:
            return np.concatenate([to_delta(f[d]["action"][:], f[d]["state"][:])[~f[d]["video"][:]] for d in self.demos])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        d, t, n, first = self.index[i]
        obs_t_O = np.clip(t - self.stride * np.arange(self.O - 1, -1, -1), 0, None)
        act_t_P = np.arange(t - self.offset, t - self.offset + self.P)
        with h5py.File(self.path) as f:  # opened per item: h5py handles don't survive DataLoader workers
            g = f[d]
            clip_P = np.clip(act_t_P, 0, n - 1)
            image_OVHWC = np.stack([np.stack([decode(j) for j in window(g[v], obs_t_O)]) for v in ("front", "wrist")], 1)
            return dict(state=window(g["state"], obs_t_O), image=image_OVHWC, action=wrap_roll(window(g["action"], clip_P)),
                        action_valid=(act_t_P >= first) & ~window(g["video"], clip_P), lang=self.lang[d])


def frames(obs):
    """Env obs -> state/image frames, with joint_state when provided by the environment."""
    out = []
    for i, (e, g, fr, wr) in enumerate(zip(obs["eef_state_list"], obs["gripper_state_list"],
                                           obs["front_rgb_list"], obs["wrist_rgb_list"])):
        frame = {"state": np.concatenate([np_(e), np_(g)]).astype(np.float32),
                 "image": np.stack([np_(fr), np_(wr)]).astype(np.uint8)}
        if "joint_state_list" in obs:
            frame["state_joint"] = np.concatenate([np_(obs["joint_state_list"][i]), np_(g)[:1]]).astype(np.float32)
        out.append(frame)
    return out


def to_env(action_A):
    """Policy action (gripper +1 close) -> RoboMME ee_pose action (gripper -1 close / +1 open, binary)."""
    return np.concatenate([action_A[:6], [-1.0 if action_A[6] > 0 else 1.0]]).astype(np.float32)


def build_datasets(cfg, root=None):
    root = Path(root or cfg.data.root)
    task_names = list(cfg.eval.tasks) or TASKS
    task = instantiate(cfg.data.task, obs_horizon=cfg.data.obs_horizon,
                       action_horizon=cfg.data.action_horizon)
    train, test = [], []
    for name in task_names:
        if not cfg.data.sources.get("robomme", False):
            continue
        path = root / "robomme" / f"{name}.{cfg.data.ext}"
        demos = RoboMMETask.demos_in(path)
        n_test = int(round(len(demos) * cfg.data.val_ratio))
        train_demos = demos[:-n_test] if n_test else demos
        test_demos = demos[-n_test:] if n_test else []
        train.append(task(path, train_demos))
        if test_demos:
            test.append(task(path, test_demos))
    return ConcatDataset(train), ConcatDataset(test)


def action_stats(dataset, delta=False):
    tasks = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
    samples = np.concatenate([task.deltas() if delta else task.actions() for task in tasks])
    return samples.mean(0), samples.std(0)
