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
- Policies subclass `src.policy.Policy` (nn.Module): `compute_loss(batch) -> {"loss", **metrics}`,
  `predict_action(obs) -> [B,P,A]`, `reset()` (called at every episode start; clear any observation cache there).
- Probes: the rollout sets `policy.probing` on every `eval.probe_every`-th call; while probing, a policy calls
  `self.record({name: float})`, and the episode logs `stats()` (mean over probed calls). Shared probe math lives in
  `src/probe.py` (`attn_stats`, `patch_similarity`, `attn_probs`). Probed calls are not timed.
- Policies: `noop`, `vilt` (LIBERO BC-ViLT, `src/vilt.py`; its `latent_queue` is the observation cache), `smolvla`
  (pretrained lerobot SmolVLA, `src/smolvla.py`; inference only).
- Hotswap models and objectives through Hydra groups `configs/{policy,data,eval,train}/<x>.yaml` with `_target_`; a new
  model or objective is a new yaml + class, never a flag. Data/eval gates: `data.sources.<suite>`, `eval.suites.<suite>`.
  Policy yamls are presets (`# @package _global_`, loaded last) that also set the data/eval/train values they need;
  CLI overrides still win.
- Observation history / cache management during rollouts: `src/rollout.py:episode` (marked `NOTE`); policies with their
  own cache (vilt, smolvla) use only the newest frame of `obs`.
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
| `{split}/attn/<module>/l<i>` | one line chart per layer: x = env step of each probed call, one series per key group, attention mass from the layer's summary query (`all` = whole prefix for smolvla vlm, `actions` for expert, `readout` for vilt), mean over episodes |

Per-layer scalars are NOT logged to WandB (too many keys); they live in `probes/*.npz` (see below):
`attn/<module>/l<i>/<q>-><k>` (mass from query group `q` to key group `k`) and `attn/<module>/l<i>/<q>/{entropy,top10}`
(entropy / log(#unmasked keys); mass on the top 10% of keys).

| key | meaning |
| --- | --- |
| `{split}/patch_{cos,reuse}` | raw-pixel patch cosine similarity between consecutive calls; fraction > 0.95 |
| `{split}/loo/{action_dev,entropy_delta,attn_shift}` | smolvla `policy.loo=true`: one chart per metric, one line per evicted chunk (`LOO_CHUNKS`): RMS change of the executed normalized actions (same noise), change in expert entropy, TV distance of expert attention over (agentview, wrist, lang, state, actions) |

Eviction = masking a chunk's prefix tokens (as if dropped from the KV cache). `policy.drop=<chunk>` evicts it for whole
episodes (closed loop: success + all probes); `policy.loo=true` keeps the baseline rollout and reruns each probed call
once per chunk.

Probe groups: vilt `spatial` (q: readout, text; k: readout, agentview, wrist, text) and `temporal` (q: readout;
k: `lag<k>` = k-th newest cached frame); smolvla `vlm` (q, k: agentview, wrist, lang, state) and `expert`
(q: actions; k: prefix groups + actions). `lag<k>` means mix cache sizes until the queue is full (first `max_seq_len` calls).

Array probes (not on WandB): `run_dir/probes/<split>/<suite>/<task>.npz` holds, per task, the mean over its episodes of
every probe stat plus `score`. smolvla: `map/vlm/l<i>/<q>` [K] = attention each prefix token receives from group q
(image tokens: 8x8 grid per view, row-major, image rotated 180 deg vs raw LIBERO); `map/vlm/layout` = token counts
[agentview, wrist, lang, state]. Beware attention sinks (a fixed token soaking up mass) when reading peaks.
`trace/<key>` [episodes, probed calls, ...] keeps every probe stat per probed call in order (NaN-padded), with
`trace/step` (env step) and `trace/gripper` (gripper qpos) for aligning to task phases.

Rollout splits: `train` = initial states of training demos; `test` = official LIBERO init states (50 for reported numbers).


## Layout
```text
cluster/launch.py     launcher (log gate, sweeps, per-exp output dirs, sbatch)
cluster/run.sbatch    one SLURM job: python -m src.run <run_dir>/config.yaml
cluster/setup.sh      once per synced <exp> dir: LIBERO clone + uv sync --group sim
configs/              Hydra: config.yaml + policy/ data/ eval/ train/ groups
src/run.py            one run: data -> policy -> train -> final eval
src/{data,policy,rollout,logger,checkpoint,train,config}.py
src/probe.py          attention / frame-reuse probe math
src/{vilt,smolvla}.py adapters for LIBERO BC-ViLT and lerobot SmolVLA
tests/                shape + smoke tests, mocked, CPU-only; tests/test_train.py = training-loop contract
                      (test_vilt.py needs LIBERO_ROOT set, otherwise skipped)
scripts/tmp_<exp>/    throwaway scripts (delete after use)
results/              small reported tables/plots only
EXPERIMENT_LOG.md     human-written only
```


## Gotchas
- LIBERO images are upside-down in both the HDF5 and the sim; keep them raw (consistent) and flip only for display.
- The raw HDF5 demos are 128 px and still contain no-op actions; sim cameras are set to 128 px to match.
- Python 3.12 forces `mujoco` 3.x (pinned 3.1.6) under `robosuite==1.4.1`; with numpy 2 (from lerobot) it runs
  (verified locally on macOS with `MUJOCO_GL=cgl`).
- torch>=2.6 `torch.load` defaults to `weights_only=True`, which rejects LIBERO's init-state pickles;
  `rollout.libero_tasks` loads them itself with `weights_only=False`.
- SmolVLA's LIBERO data is rotated 180 deg vs raw LIBERO and rendered at 256 px: `src/smolvla.py:to_lerobot` flips,
  `policy=smolvla` sets `eval.camera_px=256`.
- `robomimic` is installed without its pinned deps (`[tool.uv.dependency-metadata]`); LIBERO's BC policies only need
  its tensor utils / crop randomizer.
- `draccus` (lerobot dep) installs a top-level `tests` package; `tests/__init__.py` keeps ours importable.
- SLURM runs the worktree's code as it is when the job *starts*, not when submitted; don't edit a worktree with queued jobs.
- The launcher submits each job to whichever of `cluster/launch.py:QUEUES` (`gpu_requeue`/`ydu_lab`,
  `kempner_requeue`/`kempner_ydu_lab`, `kempner_rtx`/`kempner_ydu_lab`) has the earliest `sbatch --test-only` start;
  one job = one account, and `gpu_requeue` denies kempner accounts. `--constraint=a100|h100|h200|rtx6000pro` excludes
  MIG slices, A40s and RTX A6000s. `kempner_rtx` (RTX PRO 6000 Blackwell, 96 GB) is not preemptible.
- Requeue partitions preempt: jobs are requeued and resume from `latest.pt` (work since the last epoch checkpoint is
  lost). Logs append across requeues.
- Jobs use `uv run --no-sync`; run `uv sync --group sim` yourself after changing dependencies.

## Existing run storage
Legacy remote code: fasrc:~/cs2420-robot-cache-eviction/<exp>/. Legacy outputs use RCE_OUT_ROOT/<exp>/<ablation>, defaulting to outputs/. Check actual paths without reading .env; older cluster environment paths may be stale. Keep config.yaml, metrics.jsonl, latest.pt, videos/, and slurm logs. WandB project: cs2420-robot-cache-eviction.

## Infrastructure transition
This checkout still uses its legacy infrastructure. Do not assume the research-infra target layout is implemented. The target derives code paths as <root>/<user>/<project>/code/<exp>/ and outputs as <root>/<user>/<project>/<exp>/outputs/<ablation>/.

Hooks are disabled. Commits do not sync code. Before the user launches, explicitly sync and verify provenance using this checkout's tooling; do not change queued jobs' remote code. Adopted checkouts use `uv run python -m research_infra.sync`; legacy cluster/hooks/post-commit remains available only as a manually invoked sync script. For Modal, code ships with the user-launched app.
