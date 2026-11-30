#!/bin/bash
# Start runners in the background on the GPU this shell sees:  ./run.sh <phase> [runners] [only]
#   ./run.sh price           pricing (run it alone on the GPU: it times updates)
#   ./run.sh e1 4            four runners on this GPU (an MNIST run needs about 1 GiB)
#   ./run.sh e2 2 cifar10    only runs whose tag contains "cifar10"
#   GPU=2 ./run.sh e1 4      choose the GPU by index when the shell sees several
#   CFC_WANDB=0 ./run.sh e1  no W&B
#   ./run.sh c1 2            CIFAR-10 settings screen (13 runs at 2 000 clauses per class, about 6 GiB each)
#   ./run.sh c2 1            CIFAR-10 long runs (8 000 to 32 000 clauses per class): one runner per GPU
# Order: price (optional), e1, then  python code/report.py --choose  (fixes the fuzzy setting of e2 and c1), then e2.
# Best CIFAR-10 result: c1, then  python code/report.py --choose-cifar  (fixes the arm of c2), then c2.
# Run it once per GPU / tmux session: runners share the list through lock files and need no names.
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh
PHASE=${1:?usage: ./run.sh <price|e1|e2|c1|c2> [runners] [only]}; N=${2:-1}; ONLY=${3:-}
if [ -f STOP ]; then echo "STOP file present: remove it (rm STOP) to run again"; exit 1; fi
[ -f .cache/data/mnist.npz ] || { echo "run ./setup.sh first"; exit 1; }
if [ "$PHASE" = e2 ] && [ ! -f results/choice.json ]; then
  echo "note: results/choice.json is missing, so e2 would use the proposal setting. Run  python code/report.py --choose  after e1, or set CFC_E2_PROPOSAL=1 to go on."
  [ "${CFC_E2_PROPOSAL:-0}" = 1 ] || exit 1
fi
if [ "$PHASE" = c1 ] && [ ! -f results/choice.json ]; then
  echo "note: results/choice.json is missing, so c1 starts from the proposal setting (run  python code/report.py --choose  after e1 to start from e1's choice)"
fi
if [ "$PHASE" = c2 ] && [ ! -f results/choice_cifar.json ]; then
  echo "c2 needs the arm chosen by c1: run  python code/report.py --choose-cifar  when c1 is done"; exit 1
fi
if [ -n "${GPU:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPU; fi
mkdir -p logs
for k in $(seq "$N"); do
  LOG=logs/${PHASE}_$(hostname -s)_$(date +%m%d-%H%M%S)_$k.log
  setsid nohup python code/run.py "$PHASE" --only "$ONLY" --device cuda:0 > "$LOG" 2>&1 < /dev/null &
  echo "$! $LOG" >> logs/runners.pid
  echo "runner started (pid $!, GPU ${CUDA_VISIBLE_DEVICES:-default}): tail -f $PWD/$LOG"
  sleep 8
done
