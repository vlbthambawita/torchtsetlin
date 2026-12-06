"""Helpers to wrap your own data as Boolean datasets.

The ready-made datasets (generators, loaders, downloadable benchmarks) live in
:mod:`torchtsetlin.datasets`; their names are re-exported here for backward compatibility.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset, TensorDataset

from ..utils import as_bool_tensor, as_float_tensor, as_long_tensor

__all__ = [
    "BooleanTensorDataset",
    "TransformDataset",
    "make_xor",
    "make_noisy_xor",
    "make_parity",
    "make_2d_noisy_xor",
    "make_shapes",
    "make_3d_shapes",
    "make_segmentation_shapes",
    "make_scenes",
    "balanced_class_probabilities",
    "SCENE_CLASSES",
    "load_segmentation_boolean",
    "load_voc_segmentation_boolean",
    "load_mnist_boolean",
    "load_torchvision_boolean",
    "to_boolean_tensors",
]


class BooleanTensorDataset(TensorDataset):
    """``TensorDataset`` that coerces features to ``torch.bool`` and targets to ``long``
    (or float for regression). Keeps everything on one device for fast GPU epochs."""

    def __init__(self, x, y, device=None, regression: bool = False) -> None:
        xb = as_bool_tensor(x, device=torch.device(device) if device else None)
        if regression:
            yt = as_float_tensor(y, device=xb.device)
        else:
            yt = as_long_tensor(y, device=xb.device)
        # torch's own check is unreliable (it cannot fire in torch 2.10), issue #63
        if yt.dim() == 0 or xb.shape[0] != yt.shape[0]:
            raise ValueError(f"x has {xb.shape[0]} samples but y has {yt.shape[0] if yt.dim() else 'no'}")
        super().__init__(xb, yt)

    @property
    def x(self) -> Tensor:
        return self.tensors[0]

    @property
    def y(self) -> Tensor:
        return self.tensors[1]


class TransformDataset(Dataset):
    """Apply a (booleanizing) transform lazily to the samples of another dataset."""

    def __init__(self, base: Dataset, transform: Optional[Callable] = None, target_transform: Optional[Callable] = None):
        self.base = base
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        return len(self.base)  # type: ignore[arg-type]

    def __getitem__(self, idx):
        x, y = self.base[idx]
        if self.transform is not None:
            x = self.transform(x)
        if self.target_transform is not None:
            y = self.target_transform(y)
        return x, y


def to_boolean_tensors(x, y=None, device=None) -> Tuple[Tensor, Optional[Tensor]]:
    """Coerce ``x`` to a Boolean tensor and ``y`` to a long tensor on ``device``."""
    dev = torch.device(device) if device else None
    xb = as_bool_tensor(x, device=dev)
    yb = as_long_tensor(y, device=dev) if y is not None else None
    return xb, yb


def balanced_class_probabilities(
    labels: Tensor,
    n_classes: Optional[int] = None,
    ignore_index: Optional[int] = None,
    floor: float = 0.0,
) -> Tensor:
    """Per-class feedback probabilities that equalise how often each class is learned from.

    Dense targets are dominated by whichever class covers the most pixels, and a Tsetlin
    machine has no loss to reweight — the only lever is *which pixels produce feedback*.
    This returns ``p_k = min_j freq_j / freq_k`` (so the rarest class keeps probability 1),
    ready to pass as ``class_feedback_p`` to
    :class:`~torchtsetlin.models.SegmentationTsetlinMachine`.

    Args:
        labels: any tensor of integer labels (a label map or a flat vector).
        n_classes: number of classes (inferred from the maximum label if omitted).
        ignore_index: label to exclude from the frequency count.
        floor: lower bound on the returned probabilities; raising it (e.g. ``0.05``) keeps a
            very frequent class from being starved of feedback altogether.
    """
    y = labels.reshape(-1).long()
    if ignore_index is not None:
        y = y[y != int(ignore_index)]
    K = int(n_classes) if n_classes is not None else (int(y.max()) + 1 if y.numel() else 1)
    counts = torch.bincount(y, minlength=K).to(torch.float64)[:K]
    present = counts[counts > 0]
    if present.numel() == 0:
        return torch.ones(K, dtype=torch.float32, device=labels.device)
    p = torch.where(counts > 0, present.min() / counts.clamp_min(1), torch.ones_like(counts))
    return p.clamp(min=float(floor), max=1.0).to(torch.float32).to(labels.device)


# The datasets themselves moved to ``torchtsetlin.datasets`` (0.9); these names stay importable
# from ``torchtsetlin.data`` and ``torchtsetlin.data.datasets``.
from ..datasets.loaders import (  # noqa: E402
    load_mnist_boolean,
    load_segmentation_boolean,
    load_torchvision_boolean,
    load_voc_segmentation_boolean,
)
from ..datasets.synthetic import (  # noqa: E402
    SCENE_CLASSES,
    make_2d_noisy_xor,
    make_3d_shapes,
    make_noisy_xor,
    make_parity,
    make_scenes,
    make_segmentation_shapes,
    make_shapes,
    make_xor,
)
