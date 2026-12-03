#!/bin/bash
# Four tmux sessions, one GPU each:  ./tmux4.sh <m|c> [only] [gpus, default "0 1 2 3"]
#   ./tmux4.sh m                    sessions nnu0 .. nnu3 on GPUs 0 .. 3
#   ./tmux4.sh m fmnist             only the runs whose tag contains "fmnist" (Fashion-MNIST: 48 runs)
#   ./tmux4.sh c "" "0 3 1 2"       another choice or order of GPUs
# Attach with  tmux attach -t nnu0  (detach: Ctrl-b d). The same by hand: in each session  GPU=<i> ./run.sh <phase>
set -euo pipefail
cd "$(dirname "$0")"
PHASE=${1:?usage: ./tmux4.sh <m|c> [only] [gpus]}; ONLY=${2:-}; GPUS=${3:-0 1 2 3}
[ -f STOP ] && { echo "STOP file present: remove it (rm STOP) to run again"; exit 1; }
for g in $GPUS; do
  if tmux has-session -t "nnu$g" 2>/dev/null; then echo "session nnu$g exists already: skipped"; continue; fi
  tmux new-session -d -s "nnu$g" "cd '$PWD' && GPU=$g ./run.sh $PHASE $ONLY; exec bash"
  echo "started session nnu$g on GPU $g"
  sleep 10                      # the first runner claims its run before the next one looks
done
echo "status: ./status.sh     stop after the current epoch: ./stop.sh"
