#!/bin/bash
# Once per machine: check the environment (torchtsetlin >= 0.8.1 from this checkout), build the
# data (MNIST and Fashion-MNIST are downloaded; CIFAR-10 with the reference programme's code and
# split), run the checks of the prototype and a smoke run.
set -euo pipefail
cd "$(dirname "$0")"
. ./env.sh
echo "python: $(command -v python)  (venv: $CFC_VENV)"
if ! python - <<'PY'
import sys, torch, torchtsetlin as tt
ok = hasattr(tt, "FuzzyTsetlinMachine") and hasattr(tt.functional, "commit_fuzzy_dense")
print("torch", torch.__version__, "| torchtsetlin", tt.__version__, "from", tt.__file__, "| cuda", torch.cuda.is_available())
sys.exit(0 if ok else 1)
PY
then
  echo "this environment's torchtsetlin is older than 0.8.1: installing the checkout (git pull first)"
  python -m pip install -q -e "$REPO_DIR" --no-deps
fi
if [ ! -f .cache/data/cifar10_uint8.npz ]; then
  if [ -f ../cifar10_fuzzy/.cache/data/cifar10_uint8.npz ]; then
    mkdir -p .cache/data && cp ../cifar10_fuzzy/.cache/data/cifar10_uint8.npz .cache/data/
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
python -c "import wandb" 2>/dev/null || echo "wandb is not installed: use CFC_WANDB=0, or pip install wandb"
echo "ready: ./run.sh price, then ./run.sh e1"
