#!/bin/bash
# robomme-causal-frame-attr for MME-VLA (perceptual-framesamp-modul): paired continuations with memory frames masked
# (examples/robomme/causal.py in teacher/mme_attr.patch). One task per job; submitted by queue_causal.sh.
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200|rtx6000pro
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
set -euo pipefail
scancel --state=PENDING --name="$SLURM_JOB_NAME" --user="$USER"
cd "$SLURM_SUBMIT_DIR"
set -a; source .env; set +a
T=$RCE_OUT_ROOT/teacher
REPO=$T/robomme_policy_learning
OUT=$RCE_OUT_ROOT/train-gan/$RUN
PATCH=$PWD/scripts/tmp_train-gan/teacher/mme_attr.patch
git -C $REPO apply -R --check $PATCH 2>/dev/null || {
  git -C $REPO checkout -q -- . && git -C $REPO clean -fq examples/robomme/causal.py && git -C $REPO apply $PATCH; }
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json >/dev/null 2>&1; then
  echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}}' > $OUT/nvidia_icd.json
  export VK_ICD_FILENAMES=$OUT/nvidia_icd.json
fi
PORT=$((8000 + SLURM_JOB_ID % 1000))
export OPENPI_DATA_HOME=$T/openpi XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
cd $REPO
$HOME/venvs/mme-vla/bin/python scripts/serve_policy.py --seed=7 --port=$PORT policy:checkpoint \
  --policy.dir=$T/ckpts/perceptual-framesamp-modul/79999 --policy.config=mme_vla_suite > $OUT/server-$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
until grep -q "Creating server" $OUT/server-$SLURM_JOB_ID.log; do
  kill -0 $SERVER || { tail -30 $OUT/server-$SLURM_JOB_ID.log; exit 1; }; sleep 10
done
cd examples/robomme
$HOME/venvs/mme-vla-client/bin/python causal.py --port=$PORT --task=$1 --out=$OUT ${CAUSAL_ARGS:-}
