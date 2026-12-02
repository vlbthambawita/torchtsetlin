#!/bin/bash
# The complete CIFAR-10 example on the GPU this shell sees. In each tmux session:
#
#     export CUDA_VISIBLE_DEVICES=<this session's GPU>
#     ./run_cifar_full.sh            # one runner (use one per GPU: the largest run needs about 55 GiB)
#
# Every session takes the next free run of the same list (lock files), small models first. It stays in
# the foreground and prints the epoch lines; detach from tmux as usual. Safe to restart: finished runs
# are skipped and an interrupted run continues from its last checkpoint (models/, every 10 epochs).
# ./stop_cifar_full.sh stops all sessions after their current epoch.   ISING_WANDB=0 turns W&B off.
set -uo pipefail
cd "$(dirname "$0")"
. ../diff_tm/env.sh                                   # the Python environment of experiments/diff_tm
[ -f ../diff_tm/.cache/data/cifar10_uint8.npz ] || { echo "CIFAR-10 is not prepared: run ../diff_tm/setup.sh once"; exit 1; }
if [ -f STOP ]; then echo "STOP file present: remove it (rm STOP) to run again"; exit 1; fi
mkdir -p logs
LOG=logs/cifar_full_$(hostname -s)_gpu${CUDA_VISIBLE_DEVICES:-x}_$$.log
echo "log: $PWD/$LOG"
python code/full_cifar.py run --device cuda:0 2>&1 | tee -a "$LOG"
python code/full_cifar.py report
