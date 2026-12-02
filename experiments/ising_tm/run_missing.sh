#!/bin/bash
# The missing checks on CIFAR-10 (code/missing.py) on the GPU this shell sees. In each tmux session:
#
#     export CUDA_VISIBLE_DEVICES=<this session's GPU>
#     ./run_missing.sh price             # once per kind of GPU: seconds per epoch and peak memory (planning only)
#     ./run_missing.sh lock              # C1; then anneal (C2), ctrl (C3), conf (C4), in this order
#     ./run_missing.sh lock A_           # optional second argument: only runs whose name contains it (A_ / B_ / spatial ...)
#
# Every session takes the next free run of the phase (lock files), so several sessions can share one
# GPU if the memory allows (./run_missing.sh price tells). A phase can only be listed after the phase
# before it has finished: this script then runs `choose` for that phase, which fixes what is run next.
# It stays in the foreground and prints the epoch lines; detach from tmux as usual. Safe to restart:
# finished runs are skipped and an interrupted run continues from its last checkpoint (models/, every
# 10 epochs). ./stop_cifar_full.sh stops all sessions after their current epoch.  ISING_WANDB=0: no W&B.
set -uo pipefail
cd "$(dirname "$0")"
. ../diff_tm/env.sh                                   # the Python environment of experiments/diff_tm
[ -f ../diff_tm/.cache/data/cifar10_uint8.npz ] || { echo "CIFAR-10 is not prepared: run ../diff_tm/setup.sh once"; exit 1; }
PHASE=${1:?usage: ./run_missing.sh price|lock|anneal|ctrl|conf [part of a run name]}
ONLY=${2:-}
if [ -f STOP ]; then echo "STOP file present: remove it (rm STOP) to run again"; exit 1; fi
mkdir -p logs
if [ "$PHASE" = price ]; then
  python code/missing.py price --device cuda:0 2>&1 | tee -a "logs/missing_price_$(hostname -s).log"
  exit
fi
declare -A BEFORE=([anneal]=lock [ctrl]=anneal [conf]=ctrl)
prev=${BEFORE[$PHASE]:-}
if [ -n "$prev" ]; then                               # fix what this phase runs from the finished phase before it
  python code/missing.py choose "$prev" > "logs/missing_choice_$prev.txt" || { cat "logs/missing_choice_$prev.txt"; echo "phase $prev has to finish first"; exit 1; }
  echo "choice of phase $prev: logs/missing_choice_$prev.txt"
fi
LOG=logs/missing_${PHASE}_$(hostname -s)_gpu${CUDA_VISIBLE_DEVICES:-x}_$$.log
echo "log: $PWD/$LOG"
python code/missing.py run "$PHASE" --only "$ONLY" --device cuda:0 2>&1 | tee -a "$LOG"
python code/missing.py report
