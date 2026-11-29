#!/bin/bash
# Once per machine: check the Python environment, download the three datasets, run the tests and a smoke run.
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh
python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'cuda', torch.cuda.is_available())"
python code/data.py
python -m pytest tests -q
mkdir -p logs
python code/run.py smoke --force > logs/smoke.log 2>&1 || { tail -n 20 logs/smoke.log; exit 1; }
tail -n 1 logs/smoke.log
python -c "import wandb" 2>/dev/null || echo "wandb is not installed: use BC_WANDB=0, or pip install wandb"
echo "ready: ./run.sh main"
