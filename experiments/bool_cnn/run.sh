#!/bin/bash
# Start runners in the background on the GPU this shell sees:  ./run.sh [phase] [runners] [only]
#   ./run.sh main            one runner, phase main (all datasets)
#   ./run.sh main 3          three runners on this GPU (they share the job list through lock files)
#   ./run.sh main 2 cifar10  only jobs whose name contains "cifar10"
#   GPU=2 ./run.sh main      choose the GPU by index when the shell sees several
#   BC_WANDB=offline|0       W&B offline (wandb sync later) or off
# Run it once per GPU / tmux session. Runners need no names: any number can be started anywhere.
# ./status.sh shows progress, ./stop.sh stops.
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh
PHASE=${1:-main}; N=${2:-1}; ONLY=${3:-}
if [ -f STOP ]; then echo "STOP file present: remove it (rm STOP) to run again"; exit 1; fi
[ -f .cache/data/cifar10.pt ] || { echo "run ./setup.sh first"; exit 1; }
if [ -n "${GPU:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPU; fi
mkdir -p logs
for k in $(seq "$N"); do
  LOG=logs/${PHASE}_$(hostname -s)_$(date +%m%d-%H%M%S)_$k.log
  setsid nohup python code/run.py "$PHASE" --only "$ONLY" --device cuda:0 > "$LOG" 2>&1 < /dev/null &
  echo "$! $LOG" >> logs/runners.pid
  echo "runner started (pid $!, GPU ${CUDA_VISIBLE_DEVICES:-default}): tail -f $PWD/$LOG"
  sleep 3
done
