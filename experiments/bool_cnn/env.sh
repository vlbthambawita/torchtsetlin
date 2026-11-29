# Sourced by every script here: the Python environment and the W&B target.
PROG_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "$PROG_DIR/../.." && pwd)
# Python environment: BC_VENV=<path>, or BC_VENV=none for whatever python is active. Default: this
# folder's .venv, else one an earlier programme built on this server (torch, torchvision, wandb).
if [ -z "${BC_VENV:-}" ]; then
  BC_VENV=none
  for d in "$PROG_DIR" "$REPO_DIR/experiments/seg_simple" "$REPO_DIR/experiments/cifar10_conv_reg" "$REPO_DIR/experiments/cifar10_joint_teams"; do
    if [ -f "$d/.venv/bin/activate" ]; then BC_VENV=$d/.venv; break; fi
  done
fi
if [ "$BC_VENV" != none ] && [ -f "$BC_VENV/bin/activate" ]; then . "$BC_VENV/bin/activate"; fi
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}
export BC_WANDB_ENTITY=${BC_WANDB_ENTITY:-simulamet_mlc} BC_WANDB_PROJECT=${BC_WANDB_PROJECT:-TM_BOOL_CNN}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
