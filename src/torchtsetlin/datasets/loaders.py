"""Loaders that booleanize torchvision datasets into in-memory tensors."""

from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

__all__ = [
    "load_torchvision_boolean",
    "load_mnist_boolean",
    "load_segmentation_boolean",
    "load_voc_segmentation_boolean",
]


# --------------------------------------------------------------------------------------
# torchvision wrappers
# --------------------------------------------------------------------------------------
def _torchvision(submodule: str, who: str):
    """Import ``torchvision.<submodule>`` for ``who``, or raise an ``ImportError`` that says
    how to repair the installation.

    A torchvision built for another torch (for example the PyPI wheel next to a CPU-only
    torch) raises ``RuntimeError`` on import and ``AttributeError`` on a later attempt (the
    half-imported module stays in ``sys.modules``), hence the broad ``except`` (issue #55).
    """
    import importlib

    try:
        return importlib.import_module(f"torchvision.{submodule}")
    except ModuleNotFoundError as e:
        if e.name != "torchvision":
            raise
        raise ImportError(
            f"{who} needs torchvision, which is not installed. Install it from the same index as "
            "your torch build (see the installation page), or 'pip install torchtsetlin[vision]' "
            "with a default torch build."
        ) from e
    except Exception as e:
        raise ImportError(
            f"{who} needs a working torchvision, but importing it failed: {e}. torchvision must "
            "match your torch build: install both from the same index, e.g. "
            "'pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu' "
            "for CPU-only."
        ) from e


def load_torchvision_boolean(
    dataset_cls,
    root: str,
    train: bool,
    encoder: Optional[Callable] = None,
    threshold: float = 0.3,
    device=None,
    download: bool = True,
    max_samples: Optional[int] = None,
    **kwargs,
) -> Tuple[Tensor, Tensor]:
    """Load a torchvision dataset fully into memory and booleanize it.

    ``encoder`` receives a float tensor ``(N, C, H, W)`` scaled to ``[0, 1]`` and must return
    a Boolean tensor. By default pixels are thresholded at ``threshold`` (0.3, as in the
    original MNIST experiments). Returns ``(x_bool, y_long)`` on ``device``.
    """
    ds = dataset_cls(root=root, train=train, download=download, **kwargs)
    data = ds.data
    if not isinstance(data, Tensor):
        data = torch.as_tensor(np.asarray(data))
    if data.dim() == 3:  # (N, H, W)
        data = data.unsqueeze(1)
    elif data.dim() == 4 and data.shape[-1] in (1, 3):  # (N, H, W, C) -> (N, C, H, W)
        data = data.permute(0, 3, 1, 2)
    targets = torch.as_tensor(np.asarray(ds.targets)).long()
    if max_samples is not None:
        data, targets = data[:max_samples], targets[:max_samples]
    x = data.float() / 255.0
    if device is not None:
        x, targets = x.to(device), targets.to(device)
    xb = encoder(x) if encoder is not None else (x > threshold)
    return xb, targets


def load_mnist_boolean(
    root: str = "./data",
    train: bool = True,
    threshold: float = 0.3,
    encoder: Optional[Callable] = None,
    device=None,
    flatten: bool = False,
    max_samples: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """MNIST as Boolean tensors ``(N, 1, 28, 28)`` (or ``(N, 784)`` with ``flatten=True``).
    Requires ``torchvision``."""
    MNIST = _torchvision("datasets", "load_mnist_boolean").MNIST
    x, y = load_torchvision_boolean(
        MNIST, root, train, encoder=encoder, threshold=threshold, device=device, max_samples=max_samples
    )
    if flatten:
        x = x.reshape(x.shape[0], -1)
    return x, y


def load_segmentation_boolean(
    dataset: Dataset,
    encoder: Optional[Callable] = None,
    size: Optional[Union[int, Tuple[int, int]]] = None,
    n_bits: int = 4,
    device: Optional[Union[str, torch.device]] = None,
    max_samples: Optional[int] = None,
    ignore_index: int = 255,
    remap: Optional[dict] = None,
) -> Tuple[Tensor, Tensor]:
    """Load a torchvision *segmentation* dataset into memory as Boolean planes + label maps.

    Segmentation datasets yield ``(image, mask)`` PIL pairs rather than the packed tensors
    :func:`load_torchvision_boolean` expects, and the mask must be resized with **nearest**
    interpolation — bilinear would invent class indices that do not exist. This handles both.

    Args:
        dataset: an instantiated torchvision segmentation dataset, e.g.
            ``VOCSegmentation(root, image_set="train", download=True)`` or
            ``Cityscapes(root, split="train", target_type="semantic")``. Each sample is
            read once, so a dataset with random joint transforms yields one consistent
            image/mask draw per sample (the result is still a fixed in-memory set).
        encoder: maps a float image batch ``(N, 3, H, W)`` in ``[0, 1]`` to Boolean planes.
            Defaults to a :class:`~torchtsetlin.data.ColorThermometerEncoder` with ``n_bits``
            levels per channel, which keeps the ordering between intensities.
        size: ``H`` or ``(H, W)`` to resize to. Dense Tsetlin machines evaluate one patch per
            pixel, so full-resolution frames are expensive — 64-128 px is a sane starting
            point. ``None`` keeps the native size (all images must then already match).
        n_bits: thermometer levels per channel for the default encoder.
        device: device for the returned tensors.
        max_samples: stop after this many images.
        ignore_index: mask value to keep as the void class. Pass the same value as the
            model's ``ignore_index``.
        remap: optional ``{original_label: new_label}`` mapping applied to the masks, for
            collapsing a dataset's classes into a coarser set.

    Returns:
        ``(x_bool, labels)`` with ``x_bool`` ``(N, Z, H, W)`` and ``labels`` ``(N, H, W)``.
    """
    _vf = None

    def vf():  # torchvision is needed only to resize or to convert PIL images
        nonlocal _vf
        if _vf is None:
            _vf = _torchvision(
                "transforms.functional", "load_segmentation_boolean (to resize or read PIL images)"
            )
        return _vf

    hw = None if size is None else ((size, size) if isinstance(size, int) else tuple(size))
    n = len(dataset) if max_samples is None else min(len(dataset), int(max_samples))
    imgs, masks = [], []
    for i in range(n):
        sample = dataset[i]  # one access: a random joint transform is drawn once per pair
        img, mask = sample[0], sample[1]
        if hw is not None:
            img = vf().resize(img, list(hw))
            mask = vf().resize(mask, list(hw), interpolation=vf().InterpolationMode.NEAREST)
        img_t = img if isinstance(img, Tensor) else vf().pil_to_tensor(img)
        mask_t = mask if isinstance(mask, Tensor) else vf().pil_to_tensor(mask)
        imgs.append(img_t.float() / 255.0)
        masks.append(mask_t.squeeze(0).long())
    x = torch.stack(imgs)
    y = torch.stack(masks)
    if remap:
        out = torch.full_like(y, int(ignore_index))
        for src, dst in remap.items():
            out[y == int(src)] = int(dst)
        y = out
    if device is not None:
        x, y = x.to(device), y.to(device)
    if encoder is None:
        from ..data.encoders import ColorThermometerEncoder

        encoder = ColorThermometerEncoder(n_bits=n_bits, value_range=(0.0, 1.0))
        if device is not None:
            encoder = encoder.to(device)
    return encoder(x), y


def load_voc_segmentation_boolean(
    root: str = "./data",
    image_set: str = "train",
    size: Union[int, Tuple[int, int]] = 96,
    n_bits: int = 4,
    device=None,
    download: bool = True,
    max_samples: Optional[int] = None,
    **kwargs,
) -> Tuple[Tensor, Tensor]:
    """Pascal VOC 2012 segmentation as Boolean planes + label maps (21 classes + void).

    Void pixels keep the value ``255``, so pass ``ignore_index=255`` to the model. Requires
    ``torchvision``.
    """
    VOCSegmentation = _torchvision("datasets", "load_voc_segmentation_boolean").VOCSegmentation
    ds = VOCSegmentation(root=root, image_set=image_set, download=download, **kwargs)
    return load_segmentation_boolean(
        ds, size=size, n_bits=n_bits, device=device, max_samples=max_samples, ignore_index=255
    )
