#!/bin/bash
# Start runners in the background on the GPU this shell sees:  ./run.sh <phase> [runners] [only]
#   ./run.sh d1 4            four runners on this GPU (a run needs well under 1 GiB)
#   ./run.sh d1 1 mnist      only runs whose tag contains "mnist"
#   GPU=2 ./run.sh d1 4      choose the GPU by index when the shell sees several
#   DTM_WANDB=0 ./run.sh d1  no W&B (default: project TM_DIFF, group = phase)
# Order: d1, then  python code/report.py --choose  (fixes the settings of d1b and d2), then d1b, then d2.
# ./run_session.sh does all of this in order from one tmux session; this script starts a single phase.
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh
PHASE=${1:?usage: ./run.sh <d1|d1b|d2|ab|sc|cv|cv2> [runners] [only]}; N=${2:-1}; ONLY=${3:-}
if [ -f STOP ]; then echo "STOP file present: remove it (rm STOP) to run again"; exit 1; fi
[ -f .cache/data/mnist.npz ] || { echo "run ./setup.sh first"; exit 1; }
if [ "$PHASE" = d1b ] && [ ! -f results/choice_d1.json ]; then
  echo "d1b needs the settings chosen by d1: run  python code/report.py --choose  when d1 is done"; exit 1
fi
if [ -n "${GPU:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPU; fi
mkdir -p logs
for k in $(seq "$N"); do
  LOG=logs/${PHASE}_$(hostname -s)_$(date +%m%d-%H%M%S)_$k.log
  setsid nohup python code/run.py "$PHASE" --only "$ONLY" --device cuda:0 > "$LOG" 2>&1 < /dev/null &
  echo "$! $LOG" >> logs/runners.pid
  echo "runner started (pid $!, GPU ${CUDA_VISIBLE_DEVICES:-default}): tail -f $PWD/$LOG"
  sleep 5
done
