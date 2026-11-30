#!/bin/bash
#SBATCH --job-name=mme-framesamp-cf10-block5-bugfix
#SBATCH --array=0-3
#SBATCH --account=aseigal_lab
#SBATCH --partition=gpu_requeue
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
ROOT=/n/netscratch/aseigal_lab/Lab/nathanouyang/rce-mme-framesamp-block5-bugfix-20261130
RUNTIMES=/n/netscratch/aseigal_lab/Lab/nathanouyang/rce-mme-last32-20261130
cd "$ROOT/code"
sha256sum --check "$ROOT/source.sha256"
RUN=${RUN_NAME:-mme-framesamp-cf10-block5-bugfix}
grep -Fq "\`$RUN\`" EXPERIMENT_LOG.md || { echo "Add this run to EXPERIMENT_LOG.md first"; exit 1; }
export PATH="$RUNTIMES/bin:$PATH"
export MME_REPO="$RUNTIMES/teacher"
export MME_CKPT=/n/home12/nathanouyang/src/rce-mme-smoke/ckpts/perceptual-framesamp-modul/79999
LOCAL_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/mme-framesamp-${SLURM_JOB_ID}.XXXXXX")
export MME_SERVER_ENV="$LOCAL_ROOT/server-env"
export MME_CLIENT_ENV="$LOCAL_ROOT/client-env"
mkdir -p "$MME_SERVER_ENV" "$MME_CLIENT_ENV"
tar -xf "$RUNTIMES/server-runtime.tar" -C "$MME_SERVER_ENV"
tar -xf "$RUNTIMES/client-runtime.tar" -C "$MME_CLIENT_ENV"
export OPENPI_DATA_HOME=/n/home12/nathanouyang/src/rce-mme-smoke/openpi
export RCE_OUT_ROOT="$ROOT/outputs"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export MME_CUDA_MODULE=cuda/12.4.1-fasrc01
export MME_CUDNN_MODULE=cudnn/9.5.1.17_cuda12-fasrc01
export MME_SERVER_ENTRYPOINT=scripts/tmp_train-gan/teacher/serve_framesamp.py
export MME_CLIENT_MODULE=src.mme_framesamp
export BLOCK=5
TASKS=(BinFill PickHighlight VideoUnmask ButtonUnmask)
TASK=${TASKS[$SLURM_ARRAY_TASK_ID]}
export JAX_COMPILATION_CACHE_DIR="$ROOT/jax-cache/$TASK"
export SLURM_SUBMIT_DIR="$PWD"
bash scripts/tmp_train-gan/teacher/window.sbatch "$RUN" "$TASK" 1
