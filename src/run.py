"""One run: data, policy, logger -> train -> final eval. Cluster entry: `python -m src.run <run_dir>/config.yaml`.
Dims:
A: action dimensions.
"""
from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import torch
from hydra.utils import get_method, instantiate
from omegaconf import OmegaConf
from research_infra.monitoring import Logger
from research_infra.run_dir import mark_done, prepare_run_dir

from src.data.robomme import action_stats, build_datasets
from src.training.baseline import train


@contextmanager
def mme_server(cfg):
    server = cfg.policy.get("server")
    if server is None:
        yield
        return

    repo = Path(server.repo)
    root = Path(__file__).resolve().parents[1]
    cache_dir = Path(cfg.run_dir) / "jax-cache"
    cache_dir.mkdir(exist_ok=True)
    log = open(Path(cfg.run_dir) / "server.log", "w")
    env = {**os.environ, "OPENPI_DATA_HOME": str(server.openpi_data_home),
           "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.6", "JAX_COMPILATION_CACHE_DIR": str(cache_dir),
           "PYTHONUNBUFFERED": "1"}
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(repo / "src"),
                                         str(repo / "packages/openpi-client/src"), env.get("PYTHONPATH", "")])
    process = subprocess.Popen([str(Path.home() / "venvs/mme-vla/bin/python"), str(root / "scripts/serve_mme_vla.py"),
                                "--policy", str(server.policy), "--repo", str(repo),
                                "--checkpoint", str(server.checkpoint), "--port", str(server.port)],
                               cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(900):
            if process.poll() is not None:
                raise RuntimeError(f"MME-VLA server exited; see {cfg.run_dir}/server.log")
            try:
                with urlopen(f"http://127.0.0.1:{server.port}/healthz", timeout=2):
                    break
            except URLError:
                time.sleep(2)
        else:
            raise TimeoutError(f"MME-VLA server startup timed out; see {cfg.run_dir}/server.log")
        sys.path.insert(0, str(repo / "packages/openpi-client/src"))
        yield
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()
        log.close()


def main(cfg):
    if prepare_run_dir(cfg.run_dir, OmegaConf.to_yaml(cfg, resolve=True)) == "done":
        return
    random.seed(cfg.seed), np.random.seed(cfg.seed), torch.manual_seed(cfg.seed)
    with mme_server(cfg):
        policy = instantiate(cfg.policy).to(cfg.device)
        if cfg.get("init_from"):
            from research_infra.checkpoint import load
            policy.load_state_dict(load(cfg.init_from)["policy"], strict=False)

        train_set = test_set = None
        if cfg.train.epochs or cfg.train.get("requires_data", False):
            train_set, test_set = build_datasets(cfg)
            mean_A, std_A = action_stats(train_set, delta=cfg.policy.get("delta", False))
            policy.set_action_stats(torch.as_tensor(mean_A, device=cfg.device),
                                    torch.as_tensor(std_A, device=cfg.device))

        logger = Logger(cfg)
        evaluate = partial(get_method(cfg.eval.fn), cfg=cfg, root=cfg.data.root)
        step = get_method(cfg.train.loop)(cfg, policy, train_set, test_set, logger, evaluate)
        logger.log(evaluate(policy), step)
        logger.finish()
        mark_done(cfg.run_dir)


def cli(argv):
    main(OmegaConf.load(argv[0]))


if __name__ == "__main__":
    cli(sys.argv[1:])
