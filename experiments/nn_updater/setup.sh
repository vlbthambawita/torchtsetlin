#!/bin/bash
# Once per machine: check the environment and the data of experiments/diff_tm (this programme reads its
# caches), run the self-check and a tiny smoke run of every arm.
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh
echo "python: $(command -v python)  (venv: $NNU_VENV)"
python -c "import torch, torchtsetlin as tt; print('torch', torch.__version__, '| torchtsetlin', tt.__version__, '| cuda', torch.cuda.is_available(), '| GPUs', torch.cuda.device_count())"
for f in mnist.npz fmnist.npz cifar10_uint8.npz; do
  [ -f ../diff_tm/.cache/data/$f ] || { echo "missing ../diff_tm/.cache/data/$f: run ../diff_tm/setup.sh first"; exit 1; }
done
python -c "import matplotlib" 2>/dev/null || { echo "matplotlib is missing (activation maps): pip install matplotlib"; exit 1; }
python -c "import wandb" 2>/dev/null || echo "wandb is not installed: use NNU_WANDB=0, or pip install wandb"
mkdir -p logs
python long.py selfcheck
NNU_TINY=1 python long.py smoke > logs/smoke.log 2>&1 || { tail -n 20 logs/smoke.log; exit 1; }
tail -n 1 logs/smoke.log
echo "ready. Next: GPU=0 ./run.sh price   (seconds per epoch and memory of every arm), then ./tmux4.sh m  or  ./tmux4.sh c"
