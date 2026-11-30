#!/bin/bash
# Human-run only, locally from the train-gan worktree: bash scripts/tmp_train-gan/submit_evict.sh
# teacher-evict-sweep: kempner_rtx jobs (skips names already queued), then gpu_requeue copies of the pending ones.
set -euo pipefail
ssh fasrc 'set -e; T=~/cs2420-robot-cache-eviction/train-gan/scripts/tmp_train-gan/teacher; bash $T/queue_evict.sh && bash $T/dup_requeue.sh'
