#!/bin/bash
# Convolutional ste on Fashion-MNIST (phases cv, cv2) from one tmux session on its own GPU. Start it in
# each of the four sessions:
#
#     ./run_conv.sh            # 4 runners on this session's GPU
#     ./run_conv.sh 2          # or another number of runners
#
#   cv   the sweep: 24 runs at 200 clauses per class, seed 0, 30 epochs, validation split
#        (about 5 s per epoch on a 3090, ~1.5 GiB each)
#        then, once, the choice of the setting:  python code/report.py --choose-cv
#   cv2  the chosen setting at 20 / 200 / 2 000 clauses per class, 3 seeds, 60 epochs, against
#        ConvTsetlinMachine on the same arrays (2 000 clauses per class: ~31 s per epoch and
#        ~14 GiB per run on a 3090 alone)
# Lock files keep two runners off one run; a session waits while runs of the current phase are still in
# progress elsewhere. Safe to restart: finished runs are skipped. ./stop.sh stops after the current epoch.
set -uo pipefail
cd "$(dirname "$0")"
. ./env.sh
N=${1:-4}
[ -f .cache/data/fmnist.npz ] || { echo "run ./setup.sh first"; exit 1; }
if [ -f STOP ]; then echo "STOP file present: remove it (rm STOP) to run again"; exit 1; fi
mkdir -p logs results/runs
ME=$(hostname -s)_gpu${CUDA_VISIBLE_DEVICES:-x}_$$
. ./session_lib.sh

phase cv "$N" || exit 1
[ -f STOP ] && exit 0
flock results/.choose_cv.lock -c '[ -f results/choice_cv.json ] || python code/report.py --choose-cv' || exit 1
python code/jobs.py > /dev/null
phase cv2 "$N" || exit 1
python code/report.py
echo "[$(date +%H:%M:%S)] this session is done. REPORT.md is written; W&B project TM_DIFF (groups cv, cv2) has the curves."
