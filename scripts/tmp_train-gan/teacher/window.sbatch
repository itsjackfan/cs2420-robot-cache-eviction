#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200|rtx6000pro
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
RUN=${1:?run name required}
TASK=${2:?RoboMME task required}
grep -Fq "\`$RUN\`" EXPERIMENT_LOG.md || { echo "Add this run to EXPERIMENT_LOG.md first"; exit 1; }
REPO=${MME_REPO:?clean upstream teacher checkout at ac846a9 required}
CKPT=${MME_CKPT:?perceptual-framesamp-modul/79999 checkpoint required}
OUT_ROOT=${RCE_OUT_ROOT:-$PWD/outputs}
OUT=$OUT_ROOT/train-gan/$RUN
mkdir -p "$OUT"
export PYTHONPATH="$PWD:$REPO/src:$REPO/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$OUT_ROOT/teacher/openpi}
if [[ -n "${MME_CUDA_MODULE:-}" ]]; then module load "$MME_CUDA_MODULE"; fi
if [[ -n "${MME_CUDNN_MODULE:-}" ]]; then module load "$MME_CUDNN_MODULE"; fi
if command -v nvcc >/dev/null 2>&1; then
  CUDA_ROOT=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
  export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$CUDA_ROOT"
fi
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json >/dev/null 2>&1; then
  printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' > "$OUT/nvidia_icd.json"
  export VK_ICD_FILENAMES="$OUT/nvidia_icd.json"
fi
PORT=$((8000 + SLURM_JOB_ID % 1000))
SERVER_ENV=${MME_SERVER_ENV:-$HOME/venvs/mme-vla}
CLIENT_ENV=${MME_CLIENT_ENV:-$HOME/venvs/mme-vla-client}
uv run --no-project --python "$SERVER_ENV/bin/python" python \
  "$PWD/${MME_SERVER_ENTRYPOINT:-scripts/tmp_train-gan/teacher/serve_window.py}" \
  --repo "$REPO" --checkpoint "$CKPT" --port "$PORT" \
  > "$OUT/server-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
CLIENT=
trap 'kill "$SERVER" ${CLIENT:+"$CLIENT"} 2>/dev/null || true' EXIT
STARTED=$SECONDS
until curl --fail --silent --max-time 2 "http://127.0.0.1:$PORT/healthz" >/dev/null; do
  kill -0 "$SERVER" || { tail -30 "$OUT/server-$SLURM_JOB_ID.log"; exit 1; }
  if (( SECONDS - STARTED >= ${STARTUP_TIMEOUT:-1800} )); then
    echo "Server health check timed out"
    tail -30 "$OUT/server-$SLURM_JOB_ID.log"
    exit 1
  fi
  sleep 2
done
if [[ -n "${MME_SMOKE_ENTRYPOINT:-}" ]]; then
  uv run --no-project --python "$CLIENT_ENV/bin/python" python "$PWD/$MME_SMOKE_ENTRYPOINT" --port "$PORT" &
else
  uv run --no-project --python "$CLIENT_ENV/bin/python" python \
    -m "${MME_CLIENT_MODULE:-src.mme_causal}" --out "$OUT/$TASK" --task "$TASK" --episodes "${3:-2}" --port "$PORT" \
    --every 10 --block "${BLOCK:-1}" --split "${SPLIT:-test}" --rollouts "${ROLLOUTS:-1}" --max-steps "${MAX_STEPS:-1300}" &
fi
CLIENT=$!
while kill -0 "$CLIENT" 2>/dev/null; do
  kill -0 "$SERVER" 2>/dev/null || { echo "Server exited while client was running"; exit 1; }
  sleep 2
done
wait "$CLIENT"
