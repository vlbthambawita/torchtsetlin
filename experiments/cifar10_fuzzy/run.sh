#!/bin/bash
# Start runners in the background on the GPU this shell sees:  ./run.sh [runners] [only]
#   ./run.sh              one runner, all runs in the order of SETTINGS.md
#   ./run.sh 2            two runners on this GPU (a 4 000-clause run needs about 25 GiB)
#   ./run.sh 1 c4000      only runs whose tag contains "c4000"
#   GPU=2 ./run.sh        choose the GPU by index when the shell sees several
#   CFZ_WANDB=0 ./run.sh  no W&B
# Run it once per GPU / tmux session: runners share the list through lock files and need no names.
# ./status.sh shows progress, ./stop.sh stops (runs continue from a checkpoint later).
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh
N=${1:-1}; ONLY=${2:-}
if [ -f STOP ]; then echo "STOP file present: remove it (rm STOP) to run again"; exit 1; fi
[ -f .cache/data/cifar10_uint8.npz ] || { echo "run ./setup.sh first"; exit 1; }
if [ -n "${GPU:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPU; fi
mkdir -p logs
for k in $(seq "$N"); do
  LOG=logs/run_$(hostname -s)_$(date +%m%d-%H%M%S)_$k.log
  setsid nohup python code/run.py --only "$ONLY" --device cuda:0 > "$LOG" 2>&1 < /dev/null &
  echo "$! $LOG" >> logs/runners.pid
  echo "runner started (pid $!, GPU ${CUDA_VISIBLE_DEVICES:-default}): tail -f $PWD/$LOG"
  sleep 20      # the next runner must see the first one's claim and its memory
done
