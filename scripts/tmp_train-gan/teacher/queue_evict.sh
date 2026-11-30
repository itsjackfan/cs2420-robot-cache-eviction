#!/bin/bash
# Human-run only, from ~/cs2420-robot-cache-eviction/train-gan on a FASRC login node:
#   bash scripts/tmp_train-gan/teacher/queue_evict.sh [episodes per task, default 20]
#   DUP=gpu_requeue:ydu_lab bash ...queue_evict.sh: also submit each still-PENDING (config, suite) there under the same
#   job name; whichever copy starts first cancels the other (teacher.sbatch). Requeue preemption resumes from progress.json.
# teacher-evict-sweep: MME-VLA closed-loop memory eviction on every call (teacher.sbatch + MEM_* in mme_attr.patch),
# one job per (config, suite), kempner_rtx only, success only (no rollout dumps). Configs:
#   threshold: teacher-evict-{top,rand}<n>, evict the n most-attended / n random frames, n = 4..28
#   controls:  teacher-evict-{recent,attnnorm}<n>, evict the n newest / n highest position-normalised attention, n = 4, 8
#   pareto:    teacher-keep-<sel><k>, keep only the k highest-scored frames, sel = attn_norm attn recent uniform random
# Outputs: $RCE_OUT_ROOT/train-gan/<config>/eval/<suite>/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
set -a; source .env; set +a
grep -q '`teacher-evict-sweep`' EXPERIMENT_LOG.md || { echo 'log `teacher-evict-sweep` in EXPERIMENT_LOG.md first (and commit)'; exit 1; }
EXCLUDE=holygpu8a19102,holygpu7c2313
declare -A SUITES=(
  [counting]=BinFill,PickXtimes,SwingXtimes,StopCube
  [permanence]=VideoUnmask,VideoUnmaskSwap,ButtonUnmask,ButtonUnmaskSwap
  [reference]=PickHighlight,VideoRepick,VideoPlaceButton,VideoPlaceOrder
  [imitation]=MoveCube,InsertPeg,PatternLock,RouteStick
)
CONFIGS=()
for n in 4 8 12 16 20 24 28; do CONFIGS+=("teacher-evict-top$n attn $n 0" "teacher-evict-rand$n random $n 0"); done
for n in 4 8; do CONFIGS+=("teacher-evict-recent$n recent $n 0" "teacher-evict-attnnorm$n attn_norm $n 0"); done
for sel in attn_norm attn recent uniform random; do
  for k in 1 2 4 8 16; do CONFIGS+=("teacher-keep-${sel/_/}$k $sel 0 $k"); done
done
for c in "${CONFIGS[@]}"; do
  read -r RUN sel ev keep <<< "$c"
  OUT=$RCE_OUT_ROOT/train-gan/$RUN
  mkdir -p $OUT
  for s in counting permanence reference imitation; do
    [ -f $OUT/eval/$s/robomme-large-attr/ckpt79999/seed7/log.json ] && continue  # finished
    if [ -n "${DUP:-}" ]; then
      [ -n "$(squeue -u $USER -h -t PD -n $RUN-$s -o %i)" ] || continue
      P=${DUP%%:*} A=${DUP##*:}
    else
      [ -z "$(squeue -u $USER -h -n $RUN-$s -o %i)" ] || continue  # already queued or running
      P=kempner_rtx A=kempner_ydu_lab
    fi
    id=$(RUN=$RUN MEM_SEL=$sel MEM_EVICT=$ev MEM_KEEP=$keep ATTR_DIR= sbatch --parsable -J $RUN-$s -p $P \
      -A $A --exclude=$EXCLUDE -o $OUT/slurm-%j.out scripts/tmp_train-gan/teacher/teacher.sbatch \
      ${1:-20} ${SUITES[$s]} $s)
    echo "$RUN $s $P $id"
  done
done
