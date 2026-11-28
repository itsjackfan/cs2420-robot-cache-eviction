# cs2420-robot-cache-eviction

Read ~/.codex/AGENTS.md first. Its workflow and output style are the ground truth; this file adds project context and permission restrictions. Do not replace global conventions with older branch instructions. Read .codex/PERMISSIONS.md for the preserved workflow permissions.

Measure robot-policy observation caching and cache eviction while preserving LIBERO success. Report memory, computation, latency, and control frequency with task success.

## Compute
FASRC: `ssh fasrc`; inspect `squeue -u jfan425`, `sacct -j <job-id>`, and the job log. Use gpu_requeue/ydu_lab or kempner_requeue/kempner_ydu_lab; jobs resume after requeue.

## Code idioms
- Tensors carry Shazeer dim suffixes (`state_BOS`); one docstring legend at the top of each such file. Prefer
  einsum/einops. Global key: B batch, O obs horizon, P action horizon, V views (agentview, wrist), H height, W width,
  C rgb, S state (8 = eef pos 3 + axis-angle 3 + gripper 2), A action (7), N demo length, X sim state, F video frames.
- Batch schema (`src/data.py` and `src/rollout.py:obs_from_sim` must agree): `state [B,O,S] f32`,
  `image [B,O,V,H,W,C] u8` raw (the policy normalizes), `lang list[str]`, `action [B,P,A] f32`.
- Policies subclass `src.policies.baseline.Policy` (nn.Module + HF `PyTorchModelHubMixin`): `compute_loss(batch) -> {"loss", **metrics}`,
  `predict_action(obs) -> [B,P,A]`, `reset()` (called at every episode start; clear any observation cache there).
- Hotswap models and objectives through Hydra groups `configs/{policy,data,eval,train}/<x>.yaml`; a new model or
  objective is a new file + yaml, never a flag. Policy: `src/policies/<x>.py` + `configs/policy/<x>.yaml` (`_target_`).
  Training loop: `src/training/<x>.py:train` + `configs/train/<x>.yaml` (`loop:`). `baseline.py` in each = reference.
  Data/eval gates: `data.sources.<suite>`, `eval.suites.<suite>`.
- Observation history / cache management during rollouts: `src/rollout.py:episode` (marked `NOTE`).
- Checkpoints: `src.checkpoint.save` (atomic) to `run_dir/latest.pt`; every training loop must be resumable.


## Metrics (fixed names; `Logger` rejects anything not prefixed `train/` or `test/`)
| key | meaning |
| --- | --- |
| `train/loss`, `test/loss` | policy loss on training / held-out demos (last `val_ratio` of each task) |
| `train/{lr,grad_norm,epoch,step}` | optimizer state |
| `{split}/<k>` | policy-specific metrics returned by `compute_loss` |
| `{split}/mean_score`, `{split}/<suite>/mean_score` | mean of max episode reward (= LIBERO success rate) |
| `{split}/mean_reward` | mean summed episode reward |
| `{split}/control_hz` | executed actions / policy inference seconds |
| `{split}/<suite>/video` | first episode, mp4 (also saved in `run_dir/videos/`) |

Rollout splits: `train` = initial states of training demos; `test` = official LIBERO init states (50 for reported numbers).


## Layout
```text
cluster/launch.py     launcher (log gate, sweeps, per-exp output dirs, sbatch)
cluster/run.sbatch    one SLURM job: python -m src.run <run_dir>/config.yaml
cluster/setup.sh      once per synced <exp> dir: LIBERO clone (deps: shared venv ~/venvs/cs2420-rce)
configs/              Hydra: config.yaml + policy/ data/ eval/ train/ groups
src/run.py            one run: data -> policy -> train -> final eval
src/policies/         Policy interface + NoOpPolicy (baseline.py); one file per policy family
src/training/         training loops (baseline.py: scaffolding + make_optimizer/update); one file per loop
src/{data,rollout,logger,checkpoint,config}.py
tests/                shape + smoke tests, mocked, CPU-only; tests/test_train.py = training-loop contract
scripts/tmp_<exp>/    throwaway scripts (delete after use)
results/              small reported tables/plots only
EXPERIMENT_LOG.md     human-written only
```


## Gotchas
- LIBERO images are upside-down in both the HDF5 and the sim; keep them raw (consistent) and flip only for display.
- The raw HDF5 demos are 128 px and still contain no-op actions; sim cameras are set to 128 px to match.
- Python 3.12 forces `mujoco` 3.x (pinned 3.1.6) under `robosuite==1.4.1`; verify the sim on the first smoke run.
- SLURM runs the worktree's code as it is when the job *starts*, not when submitted; don't edit a worktree with queued jobs.
- The launcher submits each job to whichever of `cluster/launch.py:QUEUES` (`gpu_requeue`/`ydu_lab`,
  `kempner_requeue`/`kempner_ydu_lab`, `kempner_rtx`/`kempner_ydu_lab` (not preemptible)) has the earliest `sbatch --test-only` start; one job = one account, and
  `gpu_requeue` denies kempner accounts. `--constraint=a100|h100|h200|rtx6000pro` excludes MIG slices and A40s.
- Requeue partitions preempt: jobs are requeued and resume from `latest.pt` (work since the last epoch checkpoint is
  lost). Logs append across requeues.
- All worktrees share one venv, `~/venvs/cs2420-rce` (`UV_PROJECT_ENVIRONMENT`); jobs never sync it. After changing
  dependencies, update it yourself: `UV_PROJECT_ENVIRONMENT=~/venvs/cs2420-rce uv sync --group sim --inexact`. On the
  login node, launch with `UV_PROJECT_ENVIRONMENT=~/venvs/cs2420-rce uv run --no-sync --frozen python cluster/launch.py ...`.

## Existing run storage
Legacy remote code: fasrc:~/cs2420-robot-cache-eviction/<exp>/. Legacy outputs use RCE_OUT_ROOT/<exp>/<ablation>, defaulting to outputs/. Check actual paths without reading .env; older cluster environment paths may be stale. Keep config.yaml, metrics.jsonl, latest.pt, videos/, and slurm logs. WandB project: cs2420-robot-cache-eviction.

## Infrastructure transition
This checkout still uses its legacy infrastructure. Do not assume the research-infra target layout is implemented. The target derives code paths as <root>/<user>/<project>/code/<exp>/ and outputs as <root>/<user>/<project>/<exp>/outputs/<ablation>/.

Hooks are disabled. Commits do not sync code. Before the user launches, explicitly sync and verify provenance using this checkout's tooling; do not change queued jobs' remote code. Adopted checkouts use `uv run python -m research_infra.sync`; legacy cluster/hooks/post-commit remains available only as a manually invoked sync script. For Modal, code ships with the user-launched app.
