# cs2420-robot-cache-eviction

Study long-context robotic memory and frame attribution on RoboMME. Compare attention-based eviction and retention, cosine-similarity selection, Banzhaf attribution, and simple sampling controls using task success and compute metrics.

## Research focus

Measure whether selected observations causally affect policy behavior and task success through paired counterfactual rollouts. Report success, action changes, memory use, inference latency, and control frequency. RoboMME-specific policy and runner code currently lives on `train-gan`; `main` still contains the earlier LIBERO baseline implementation.

## Infrastructure

The project uses the shared [`research-infra`](research-infra) submodule for run directories, checkpoints, logging, sync, and launch orchestration. FASRC-specific paths and SLURM behavior live in `compute/launch.py`, `compute/run.sbatch`, and `compute/setup.sh`.

Initialize the submodule and install the local development dependencies:

```bash
git submodule update --init --recursive
uv sync --group dev
uv run pytest -q
```

Configure the shared and project environment files on FASRC at `<root>/<user>/.env` and `<root>/<user>/<project>/.env`. Do not commit them. From the local checkout, explicitly sync a clean experiment worktree before launching:

```bash
uv run python -m research_infra.sync
```

On FASRC, run `bash compute/setup.sh` once from the synced code worktree to install simulator dependencies and prepare shared assets. The current setup script still provisions the LIBERO baseline; RoboMME execution needs its benchmark and policy integration from `train-gan`. Do not edit synced code while jobs are queued.

## Experiments

Create the experiment worktree at `.pi/worktrees/<exp>` and branch `<exp>`. The launcher finds worktrees by branch name.

The shared launcher expects the format shown in `research-infra/EXPERIMENT_LOG.example.md`: an experiment heading with non-empty `QUESTION` and `HYPOTHESIS` fields, plus tagged ablation lines. The existing experiment log is preserved as-is in this migration; its legacy format does not pass the new launcher gate and needs human migration before launching.

After logging the ablation and syncing its committed worktree, launch from the local repository:

```bash
uv run python -m research_infra.launch <ablation> "<hydra overrides>"
```

Use `--dry-run` to inspect the generated configuration and submit command. Comma-separated override values create one job per combination. The launcher validates the log entry, clean worktree, synced commit, and run-config identity before submission. Matching completed runs are skipped; matching incomplete runs resume; conflicting configs require explicit `--force-override`.

## Paths and outputs

Code syncs to `<root>/<user>/<project>/code/<exp>/`. Experiment outputs use `<root>/<user>/<project>/<exp>/outputs/<ablation>/`; the FASRC adapter links experiment output directories to netscratch. Keep RoboMME datasets and model checkpoints in the project’s shared data storage, outside the code worktree.

Each run stores its resolved `config.yaml`, `freeze.txt`, SLURM output, `metrics.jsonl`, `latest.pt`, videos, and WandB metadata. Successful runs receive a `DONE` marker. WandB project: `cs2420-robot-cache-eviction`; run name `<exp>/<ablation>`, group `<exp>`.

Metrics use the shared `train/` and `test/` namespaced schema. Evaluation control frequency is logged as `test/perf/control_hz` or `train/perf/control_hz`.
