#!/bin/bash
# ./stop.sh   every runner writes a checkpoint after its current epoch and exits (creates STOP).
# To continue: rm STOP, then ./tmux4.sh <phase> again (kill the old sessions first: tmux kill-session -t nnu0 ...).
cd "$(dirname "$0")"
touch STOP
echo "STOP created. Runners exit after their current epoch. Remove it (rm STOP) before the next start."
