"""Train/test splitting and class balancing."""

from __future__ import annotations

import warnings
from typing import Tuple

import torch
from torch import Tensor

__all__ = ["stratified_split", "random_oversample"]


def stratified_split(y: Tensor, test_size: float = 0.2, seed: int = 0) -> Tuple[Tensor, Tensor]:
    """Seeded stratified train/test split: ``round(test_size * n_c)`` samples of every class
    ``c`` go to the test split. Returns sorted ``(train_idx, test_idx)``.

    The count is rounded per class, so a very small class can end up in one split only: with
    ``test_size=0.2`` a class of one or two samples gets no test sample (``round(0.4) = 0``).
    A ``UserWarning`` names the classes this happens to; the split itself is not changed.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")
    y = torch.as_tensor(y).long().cpu()
    g = torch.Generator().manual_seed(int(seed))
    train, test = [], []
    no_test, no_train = [], []
    for c in torch.unique(y):
        idx = torch.nonzero(y == c).flatten()
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        k = int(round(test_size * idx.numel()))
        if k == 0:
            no_test.append(int(c))
        elif k == idx.numel():
            no_train.append(int(c))
        test.append(idx[:k])
        train.append(idx[k:])
    for classes, split in ((no_test, "test"), (no_train, "training")):
        if classes:  # issue #62
            shown = ", ".join(str(c) for c in classes[:10]) + (", ..." if len(classes) > 10 else "")
            warnings.warn(
                f"stratified_split: {len(classes)} class(es) have no {split} sample at "
                f"test_size={test_size} (too few samples): {shown}",
                UserWarning,
                stacklevel=2,
            )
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
