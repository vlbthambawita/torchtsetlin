"""Train/test splitting and class balancing."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

__all__ = ["stratified_split", "random_oversample"]


def stratified_split(y: Tensor, test_size: float = 0.2, seed: int = 0) -> Tuple[Tensor, Tensor]:
    """Seeded stratified train/test split: ``round(test_size * n_c)`` samples of every class
    ``c`` go to the test split. Returns sorted ``(train_idx, test_idx)``."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")
    y = torch.as_tensor(y).long().cpu()
    g = torch.Generator().manual_seed(int(seed))
    train, test = [], []
    for c in torch.unique(y):
        idx = torch.nonzero(y == c).flatten()
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        k = int(round(test_size * idx.numel()))
        test.append(idx[:k])
        train.append(idx[k:])
    return torch.sort(torch.cat(train)).values, torch.sort(torch.cat(test)).values


def random_oversample(idx: Tensor, y: Tensor, seed: int = 0) -> Tensor:
    """Random oversampling (imbalanced-learn's ``RandomOverSampler``): every class of
    ``y[idx]`` is topped up with samples drawn with replacement until it is as large as
    the largest class. Returns the original indices followed by the drawn ones."""
    y = torch.as_tensor(y).long().cpu()
    idx = torch.as_tensor(idx).long().cpu()
    g = torch.Generator().manual_seed(int(seed))
    yi = y[idx]
    classes, counts = torch.unique(yi, return_counts=True)
    extra = [idx]
    for c, n in zip(classes.tolist(), counts.tolist()):
        need = int(counts.max()) - n
        if need:
            pool = idx[yi == c]
            extra.append(pool[torch.randint(pool.numel(), (need,), generator=g)])
    return torch.cat(extra)
