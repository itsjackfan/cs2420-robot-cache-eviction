#!/bin/bash
# Human-run only, from ~/cs2420-robot-cache-eviction/train-gan on a FASRC login node:
#   RUN=<run name> bash scripts/tmp_train-gan/teacher/queue_causal.sh [tasks, comma-separated, default all 16]
# MME-VLA robomme-causal-frame-attr (causal.sbatch): one job per task, submitted to every queue below under one job
# name; the first copy to start cancels its pending siblings. Outputs: $RCE_OUT_ROOT/train-gan/$RUN/causal/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
set -a; source .env; set +a
export RUN=${RUN:-robomme-causal-frame-attr-mme-vla}
grep -q "\`$RUN\`" EXPERIMENT_LOG.md || { echo "log \`$RUN\` in EXPERIMENT_LOG.md first (and commit)"; exit 1; }
OUT=$RCE_OUT_ROOT/train-gan/$RUN
mkdir -p $OUT
EXCLUDE=holygpu8a19102,holygpu7c2313
QUEUES="gpu_requeue:ydu_lab kempner_requeue:kempner_ydu_lab kempner_rtx:kempner_ydu_lab"
TASKS=${1:-BinFill,PickXtimes,SwingXtimes,StopCube,VideoUnmask,VideoUnmaskSwap,ButtonUnmask,ButtonUnmaskSwap,PickHighlight,VideoRepick,VideoPlaceButton,VideoPlaceOrder,MoveCube,InsertPeg,PatternLock,RouteStick}
for t in ${TASKS//,/ }; do
  for q in $QUEUES; do
    id=$(sbatch --parsable -J $RUN-$t -p ${q%%:*} -A ${q##*:} --exclude=$EXCLUDE -o $OUT/slurm-%j.out \
      scripts/tmp_train-gan/teacher/causal.sbatch $t)
    echo "$t ${q%%:*} $id"
  done
done
squeue -u $USER -o "%.10i %.40j %.14P %.9T %R" | grep -E "JOBID|$RUN"
