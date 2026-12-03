#!/bin/bash
# One run. Submitted only by compute/launch.py from the synced code dir <root>/<user>/<project>/code/<exp>/:
#   sbatch compute/run.sbatch <run_dir>/config.yaml   (partition + account chosen per job by FASRC.best_queue)
#SBATCH --constraint=a100|h100|h200
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PWD"
uv pip freeze > "$(dirname "$1")/freeze.txt"
# ../../../.env = <root>/<user>/.env (shared keys), ../../.env = <root>/<user>/<project>/.env (project keys);
# --no-sync: concurrent jobs must not rewrite the shared .venv
uv run --no-sync --env-file ../../../.env --env-file ../../.env python -m src.run "$1"
