#!/bin/bash
# Once per machine: check the environment (torchtsetlin >= 0.8.1 from this checkout), download
# MNIST and Fashion-MNIST, prepare CIFAR-10 (the reference programme's files and split), run the checks
# of the prototype and a smoke run.
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh
echo "python: $(command -v python)  (venv: $DTM_VENV)"
if ! python -c "import sys, torch, torchtsetlin as tt; print('torch', torch.__version__, '| torchtsetlin', tt.__version__, '| cuda', torch.cuda.is_available()); sys.exit(0 if hasattr(tt, 'FuzzyTsetlinMachine') else 1)"; then
  echo "this environment's torchtsetlin is older than 0.8: installing the checkout (git pull first)"
  python -m pip install -q -e "$REPO_DIR" --no-deps
fi
export CBC_CACHE=$PROG_DIR/.cache        # the CIFAR-10 reference programme's data code writes its cache here
if [ ! -f .cache/data/cifar10_uint8.npz ]; then
  mkdir -p .cache/data
  SRC=""
  for d in ../conv_fuzzy_tm ../cifar10_fuzzy; do [ -f "$d/.cache/data/cifar10_uint8.npz" ] && SRC=$d/.cache/data/cifar10_uint8.npz && break; done
  if [ -n "$SRC" ]; then cp "$SRC" .cache/data/
  else
    if [ -d "$REPO_DIR/data/cifar-10-batches-py" ]; then FROM=(--from-dir "$REPO_DIR/data/cifar-10-batches-py"); else FROM=(); fi
    ( cd ../cifar10_batch_clauses/code && python data.py "${FROM[@]}" )
  fi
fi
python code/data.py
python -c "import pytest" 2>/dev/null && python -m pytest tests -q || echo "pytest is not installed: the checks of the prototype were not run here"
mkdir -p logs
python code/run.py smoke > logs/smoke.log 2>&1 || { tail -n 20 logs/smoke.log; exit 1; }
tail -n 1 logs/smoke.log
python -c "import wandb" 2>/dev/null || echo "wandb is not installed: use DTM_WANDB=0, or pip install wandb"
echo "ready: ./run_session.sh   (in each tmux session)"
