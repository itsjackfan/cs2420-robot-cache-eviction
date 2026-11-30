#!/bin/bash
# Human-run only: bash scripts/tmp_train-gan/teacher/dup_requeue.sh [partition:account, default gpu_requeue:ydu_lab]
# Adds a copy of every still-PENDING teacher-evict-sweep job on the given queue (queue_evict.sh DUP mode).
DUP=${1:-gpu_requeue:ydu_lab} exec bash "$(dirname "$0")/queue_evict.sh"
