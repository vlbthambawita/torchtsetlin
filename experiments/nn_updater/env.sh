# Sourced by every script here: the Python environment and the W&B target.
PROG_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "$PROG_DIR/../.." && pwd)
# Python environment: NNU_VENV=<path>, or NNU_VENV=none for whatever python is active. Default: this folder's
# .venv, else the one of experiments/diff_tm or of an earlier programme on this server.
if [ -z "${NNU_VENV:-}" ]; then
  NNU_VENV=none
  for d in "$PROG_DIR" "$REPO_DIR/experiments/diff_tm" "$REPO_DIR/experiments/conv_fuzzy_tm" "$REPO_DIR/experiments/cifar10_fuzzy" \
           "$REPO_DIR/experiments/cifar10_conv_reg" "$REPO_DIR/experiments/seg_simple" "$REPO_DIR/experiments/cifar10_joint_teams" \
           "$REPO_DIR/experiments/cifar10_batch_clauses"; do
    if [ -f "$d/.venv/bin/activate" ]; then NNU_VENV=$d/.venv; break; fi
  done
fi
if [ "$NNU_VENV" != none ] && [ -f "$NNU_VENV/bin/activate" ]; then . "$NNU_VENV/bin/activate"; fi
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}   # simulamet_mlc/TM_DIFF, groups nnu-m and nnu-c
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
