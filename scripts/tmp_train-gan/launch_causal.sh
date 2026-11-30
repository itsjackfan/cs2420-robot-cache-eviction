#!/bin/bash
# Human-run only, locally from the train-gan worktree: bash scripts/tmp_train-gan/launch_causal.sh
# Commits + pushes + syncs, then submits robomme-causal-frame-attr for Octo, RT-1-X (launcher) and MME-VLA (queue_causal.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
git commit -qam "docs: log robomme-causal-frame-attr runs" || true
git push -q
bash cluster/hooks/post-commit
ssh fasrc 'bash -l -s' <<'EOF'
set -euo pipefail
cd ~/cs2420-robot-cache-eviction/train-gan
set -a; source .env; set +a
O=/n/holylabs/ydu_lab/Lab/jfan425/cs2420-rce/train-gan
T=BinFill,PickXtimes,SwingXtimes,StopCube,VideoUnmask,VideoUnmaskSwap,ButtonUnmask,ButtonUnmaskSwap,PickHighlight,VideoRepick,VideoPlaceButton,VideoPlaceOrder,MoveCube,InsertPeg,PatternLock,RouteStick
uv run --no-sync python cluster/launch.py robomme-causal-frame-attr-octo-w4 "policy=octo_small_robomme data=robomme eval=robomme train=causal data.obs_horizon=4 eval.tasks=[] +init_from=$O/robomme-octo-p4-w4/latest.pt train.task=$T"
uv run --no-sync python cluster/launch.py robomme-causal-frame-attr-rt1x-w15 "policy=rt1x_robomme data=robomme eval=robomme train=causal eval.tasks=[] +init_from=$O/robomme-attr-rt1x-w15-delta-noidle-50k/latest.pt train.task=$T"
bash scripts/tmp_train-gan/teacher/queue_causal.sh
EOF
