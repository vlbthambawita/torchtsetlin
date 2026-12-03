#!/bin/bash
# Phase v085: the simple Kvasir-SEG model trained with the torchtsetlin >= 0.8.5 tools (v085.py).
# 4 arms (base, aug, band, aug_band) x 3 seeds = 12 runs, split statically over runner slots.
#
#   ./run_v085.sh <slot> <GPU index> [n_slots]      one per tmux session, e.g. on the A100s (GPUs 0, 3, 1):
#       ./run_v085.sh 0 0        ./run_v085.sh 1 3        ./run_v085.sh 2 1
#   A run uses about 1 GiB; two runners per GPU: n_slots=6 and slots 0..5, e.g. slots 0 and 3 on GPU 0.
#   python v085.py --list [--n-slots N]             which jobs exist, which slot runs them, which are done
#
# Resumable: a finished run (results/v085/<tag>.json) is skipped; an interrupted one restarts from epoch 1.
set -euo pipefail
SLOT=${1:?usage: run_v085.sh <slot> <GPU index> [n_slots]}
GPU=${2:?usage: run_v085.sh <slot> <GPU index> [n_slots]}
NSLOTS=${3:-3}
cd "$(dirname "$0")"
. ./env.sh
[ -f .cache/data/kvasir_64.pt ] || { echo "run ./setup.sh first (builds .cache/data/kvasir_64.pt)"; exit 1; }
mkdir -p logs
DEV=$(./gpu_device.sh "$GPU") || exit 1
export CUDA_VISIBLE_DEVICES=$DEV
echo "v085 slot $SLOT/$NSLOTS on GPU $DEV, log logs/v085_slot$SLOT.log"
python v085.py --slot "$SLOT" --n-slots "$NSLOTS" --device cuda:0 2>&1 | tee -a "logs/v085_slot$SLOT.log"
