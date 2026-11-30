"""CPU smoke for src/causal.py + the act() hooks: fake deterministic env, random-init RT-1-X and Octo-Small.
Usage: uv run --no-sync python scripts/tmp_train-gan/causal_smoke.py"""
import sys
import tempfile
import types

import numpy as np
import torch
from omegaconf import OmegaConf

import src.policies.octo as octo
import src.policies.rt1x as rt1x
from src.causal import attribute

rt1x.encode_language = lambda path, texts, device: torch.ones(len(texts), 512, device=device)
octo.encode_language = lambda texts, device: torch.ones(len(texts), 16, 768, device=device)


class Env:
    def __init__(self, n_video=3, length=14):
        self.n_video, self.length = n_video, length

    def obs(self, n):
        img = lambda: np.full((64, 64, 3), int(self.pose.sum() * 1000) % 255, np.uint8)
        return {"eef_state_list": [self.pose.copy()] * n, "gripper_state_list": [np.zeros(2)] * n,
                "front_rgb_list": [img() for _ in range(n)], "wrist_rgb_list": [img() for _ in range(n)]}

    def reset(self):
        self.pose, self.t = np.zeros(6), 0
        return self.obs(self.n_video + 1), {"task_goal": ["pick up the cube"]}

    def step(self, a):
        self.pose, self.t = self.pose + 0.01 * np.tanh(a[:6]), self.t + 1
        done = self.t >= self.length
        return self.obs(1), 0.0, done, False, {"status": ("success" if self.pose[0] > 0 else "fail") if done else "ongoing"}

    def close(self):
        pass


class Builder:
    def __init__(self, **kw):
        pass

    def make_env_for_episode(self, e):
        return Env()


sys.modules["robomme"] = types.ModuleType("robomme")
sys.modules["robomme.env_record_wrapper"] = types.SimpleNamespace(BenchmarkEnvBuilder=Builder)


def check_hooks():
    obs = {"state": torch.zeros(1, 4, 8), "image": torch.randint(0, 255, (1, 4, 2, 64, 64, 3), dtype=torch.uint8),
           "lang": ["pick up the cube"]}
    none_O, first_O = torch.zeros(4, dtype=torch.bool), torch.tensor([True, False, False, False])
    p = rt1x.RT1XPolicy(obs_horizon=4, pretrained=False, lang_cache="unused").eval()
    a0, l0 = p.act(obs, none_O, 0)
    assert torch.equal(a0, p.predict_action(obs)) and torch.isfinite(p.act(obs, first_O, 0)[1]).all()
    assert not torch.equal(l0, p.act(obs, first_O, 0)[1])
    q = octo.OctoPolicy(size="small", action_horizon=4).eval()
    b0, b1 = q.act(obs, none_O, 3)[0], q.act(obs, none_O, 3)[0]
    assert torch.equal(b0, b1) and torch.isfinite(q.act(obs, first_O, 3)[0]).all()
    assert not torch.equal(b0, q.act(obs, first_O, 3)[0])
    print("hooks ok")


def run(policy, O, stride, n_exec, rollouts):
    run_dir = tempfile.mkdtemp()
    cfg = OmegaConf.create(dict(run_dir=run_dir, seed=0, data=dict(obs_horizon=O, task=dict(obs_stride=stride)),
                                eval=dict(n_action_steps=n_exec, max_steps=50),
                                train=dict(task="BinFill", split="train", episodes=1, branches=2, frames=2,
                                           rollouts=rollouts, persist=True)))
    attribute(cfg, policy.eval(), None, None, None, None)
    f = np.load(f"{run_dir}/causal/BinFill_e0.npz")
    assert len(f["score"]) == 2 * 3 * rollouts and (f["replay_err"] == 0).all(), (len(f["score"]), f["replay_err"])
    full = f["frame"] == -1
    assert (f["slot"][~full] >= 0).all() and (f["slot"][~full] < O - 1).all()
    print(run_dir)


check_hooks()
run(rt1x.RT1XPolicy(obs_horizon=4, pretrained=False, lang_cache="unused"), O=4, stride=1, n_exec=1, rollouts=1)
run(octo.OctoPolicy(size="small", action_horizon=4), O=4, stride=2, n_exec=4, rollouts=2)
print("smoke ok")
