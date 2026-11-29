# Sourced by every script here: the Python environment and the W&B target.
PROG_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "$PROG_DIR/../.." && pwd)
# Python environment: CFC_VENV=<path>, or CFC_VENV=none for whatever python is active. Default: this
# folder's .venv, else one an earlier programme built on this server (torch, numpy, wandb, and
# torchtsetlin installed from this checkout).
if [ -z "${CFC_VENV:-}" ]; then
  CFC_VENV=none
  for d in "$PROG_DIR" "$REPO_DIR/experiments/cifar10_fuzzy" "$REPO_DIR/experiments/cifar10_conv_reg" "$REPO_DIR/experiments/seg_simple" \
           "$REPO_DIR/experiments/cifar10_joint_teams" "$REPO_DIR/experiments/cifar10_batch_clauses"; do
    if [ -f "$d/.venv/bin/activate" ]; then CFC_VENV=$d/.venv; break; fi
  done
fi
if [ "$CFC_VENV" != none ] && [ -f "$CFC_VENV/bin/activate" ]; then . "$CFC_VENV/bin/activate"; fi
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}   # simulamet_mlc/TM_CIFAR and TM_CONV_FUZZY
export CBC_CACHE=$PROG_DIR/.cache        # the reference programme's data code writes its cache here
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
