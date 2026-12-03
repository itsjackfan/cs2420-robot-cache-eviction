#!/bin/bash
# One run. Submitted only by compute/launch.py from the synced code dir <root>/<user>/<project>/code/<exp>/:
#   sbatch compute/run.sbatch <run_dir>/config.yaml   (partition + account chosen per job by FASRC.best_queue)
#SBATCH --constraint=a100|h100|h200
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.4.1-fasrc01 cudnn/9.5.1.17_cuda12-fasrc01
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PWD"
if command -v nvcc >/dev/null 2>&1; then
  CUDA_ROOT=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
  export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$CUDA_ROOT"
fi
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json >/dev/null 2>&1; then
  printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' > "$(dirname "$1")/nvidia_icd.json"
  export VK_ICD_FILENAMES="$(dirname "$1")/nvidia_icd.json"
fi
uv pip freeze > "$(dirname "$1")/freeze.txt"
# ../../../.env = <root>/<user>/.env (shared keys), ../../.env = <root>/<user>/<project>/.env (project keys);
# --no-sync: concurrent jobs must not rewrite the shared .venv
uv run --no-sync --env-file ../../../.env --env-file ../../.env python -m src.run "$1"
