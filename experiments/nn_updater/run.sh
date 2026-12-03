#!/bin/bash
# One runner in the foreground on one GPU (for a tmux session):  GPU=<index> ./run.sh <phase> [only]
#   GPU=0 ./run.sh price         2 epochs of every arm at full size: seconds per epoch, peak memory
#   GPU=0 ./run.sh m             flat MNIST and Fashion-MNIST: 96 runs (8 arm rows x 2 data sets x augmentation off/on x 3 seeds)
#   GPU=0 ./run.sh c             flat CIFAR-10, 2 000 clauses per class: 14 runs (7 arms x augmentation off/on, seed 0)
#   GPU=1 ./run.sh c mech_full   only runs whose tag contains "mech_full"
# Runners started in several sessions share the work through lock files; a finished run is never repeated and an
# interrupted one continues from its last checkpoint. NNU_WANDB=0 switches W&B off.
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh
PHASE=${1:?usage: GPU=<index> ./run.sh <price|m|c> [only]}; ONLY=${2:-}
if [ -f STOP ]; then echo "STOP file present: remove it (rm STOP) to run again"; exit 1; fi
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU=<index>}
mkdir -p logs
LOG=logs/${PHASE}_$(hostname -s)_gpu${GPU}_$(date +%m%d-%H%M%S).log
echo "phase $PHASE on GPU $GPU, log: $PWD/$LOG"
python long.py "$PHASE" --only "$ONLY" --device cuda:0 2>&1 | tee "$LOG"
if [ "$PHASE" = price ]; then python long.py report | awk '/^## Price/{f=1} f&&/^## /&&!/Price/{exit} f'; fi
