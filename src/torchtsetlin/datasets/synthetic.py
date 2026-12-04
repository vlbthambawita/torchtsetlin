"""Generated Boolean datasets: XOR variants, shapes, volumes and segmentation scenes."""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
from torch import Tensor

__all__ = [
    "SCENE_CLASSES",
    "make_xor",
    "make_noisy_xor",
    "make_parity",
    "make_2d_noisy_xor",
    "make_shapes",
    "make_3d_shapes",
    "make_segmentation_shapes",
    "make_scenes",
]


# --------------------------------------------------------------------------------------
# Synthetic
# --------------------------------------------------------------------------------------
def make_xor(n: int, n_features: int = 2, seed: Optional[int] = 0, device=None) -> Tuple[Tensor, Tensor]:
    """Random Boolean vectors labelled by ``x0 XOR x1`` (other features are distractors)."""
    return make_noisy_xor(n, n_features=n_features, noise=0.0, seed=seed, device=device)


def make_noisy_xor(
    n: int, n_features: int = 12, noise: float = 0.4, seed: Optional[int] = 0, device=None
) -> Tuple[Tensor, Tensor]:
    """The *Noisy XOR* benchmark of the original Tsetlin machine paper: 12 Boolean features
    of which only the first two matter (``y = x0 XOR x1``); a fraction ``noise`` of the
    training labels are flipped."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    x = torch.randint(0, 2, (n, n_features), generator=g).bool()
    y = (x[:, 0] ^ x[:, 1]).long()
    if noise > 0:
        flip = torch.rand(n, generator=g) < noise
        y = torch.where(flip, 1 - y, y)
    dev = torch.device(device) if device else None
    return (x.to(dev), y.to(dev)) if dev else (x, y)


def make_parity(n: int, n_bits: int = 4, n_features: int = 8, seed: Optional[int] = 0, device=None) -> Tuple[Tensor, Tensor]:
    """Parity of the first ``n_bits`` features (harder than XOR)."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    x = torch.randint(0, 2, (n, n_features), generator=g).bool()
    y = (x[:, :n_bits].long().sum(dim=1) % 2).long()
    dev = torch.device(device) if device else None
    return (x.to(dev), y.to(dev)) if dev else (x, y)


def make_2d_noisy_xor(
    n: int, size: int = 4, noise: float = 0.0, seed: Optional[int] = 0, device=None, max_tries: int = 200
) -> Tuple[Tensor, Tensor]:
    """2D Noisy XOR of the Convolutional TM paper: a ``size x size`` binary image whose
    pixels are random, except for one ``2 x 2`` patch (at a random position) that carries
    the class pattern.

    Class ``1`` patterns are the diagonals ``[[1,0],[0,1]]`` / ``[[0,1],[1,0]]``, class ``0``
    patterns are the horizontal bars ``[[1,1],[0,0]]`` / ``[[0,0],[1,1]]``. Backgrounds are
    resampled so that no *other* window contains any of the four patterns (otherwise the
    label would be ambiguous). A fraction ``noise`` of the labels is flipped.

    Returns images ``(n, 1, size, size)`` and labels ``(n,)``.
    """
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    patterns = torch.tensor(
        [[[1, 1], [0, 0]], [[0, 0], [1, 1]], [[1, 0], [0, 1]], [[0, 1], [1, 0]]], dtype=torch.bool
    )  # first two -> class 0, last two -> class 1
    y = torch.randint(0, 2, (n,), generator=g)
    variant = torch.randint(0, 2, (n,), generator=g)
    which = y * 2 + variant
    py = torch.randint(0, size - 1, (n,), generator=g)
    px = torch.randint(0, size - 1, (n,), generator=g)
    x = torch.randint(0, 2, (n, 1, size, size), generator=g).bool()
    ar = torch.arange(n)

    def stamp(imgs: Tensor, idx: Tensor) -> None:
        pat = patterns[which[idx]]  # (k, 2, 2)
        for dy in range(2):
            for dx in range(2):
                imgs[idx, 0, py[idx] + dy, px[idx] + dx] = pat[:, dy, dx]

    def ambiguous(imgs: Tensor) -> Tensor:
        win = imgs[:, 0].unfold(1, 2, 1).unfold(2, 2, 1)  # (n, size-1, size-1, 2, 2)
        hit = torch.zeros(imgs.shape[0], size - 1, size - 1, dtype=torch.bool)
        for pat in patterns:
            hit |= (win == pat).all(dim=-1).all(dim=-1)
        hit[ar, py, px] = False  # the placed patch is allowed
        return hit.any(dim=(1, 2))

    stamp(x, ar)
    bad = ambiguous(x)
    tries = 0
    while bool(bad.any()) and tries < max_tries:
        idx = torch.nonzero(bad).flatten()
        x[idx] = torch.randint(0, 2, (idx.numel(), 1, size, size), generator=g).bool()
        stamp(x, idx)
        bad = ambiguous(x)
        tries += 1
    if noise > 0:
        flip = torch.rand(n, generator=g) < noise
        y = torch.where(flip, 1 - y, y)
    dev = torch.device(device) if device else None
    return (x.to(dev), y.long().to(dev)) if dev else (x, y.long())


def make_shapes(n: int, size: int = 8, seed: Optional[int] = 0, device=None) -> Tuple[Tensor, Tensor]:
    """Toy image classification: a hollow ``3x3`` circle (class 0) or a ``3x3`` cross (class 1)
    at a random position in a ``size x size`` image (Chapter 4 of the Tsetlin machine book).
    Returns ``(n, 1, size, size)`` Boolean images and labels."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    x = torch.zeros(n, 1, size, size, dtype=torch.bool)
    y = torch.randint(0, 2, (n,), generator=g)
    circle = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.bool)
    cross = torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.bool)
    py = torch.randint(0, size - 2, (n,), generator=g)
    px = torch.randint(0, size - 2, (n,), generator=g)
    for i in range(n):
        x[i, 0, py[i] : py[i] + 3, px[i] : px[i] + 3] = cross if y[i] == 1 else circle
    dev = torch.device(device) if device else None
    return (x.to(dev), y.long().to(dev)) if dev else (x, y.long())


def make_3d_shapes(
    n: int, size: Tuple[int, int, int] = (8, 12, 12), seed: Optional[int] = 0, device=None
) -> Tuple[Tensor, Tensor]:
    """Toy volume classification that needs depth context: a ``3x3x3`` shape at a random
    position in a ``(D, H, W)`` volume.

    Class 0 (*spindle*) stacks the 2D slices ``plus, dot, plus``; class 1 (*3D cross*) stacks
    ``dot, plus, dot``. Every single slice therefore looks the same in both classes (a plus
    or a dot) — only their order along depth tells them apart, which a 3D window with
    ``kd = 3`` sees in one clause.

    Returns ``(n, 1, D, H, W)`` Boolean volumes and labels."""
    D, H, W = (int(v) for v in size)
    if min(D, H, W) < 3:
        raise ValueError("every side of the volume must be at least 3")
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    x = torch.zeros(n, 1, D, H, W, dtype=torch.bool)
    y = torch.randint(0, 2, (n,), generator=g)
    plus = torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.bool)
    dot = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.bool)
    spindle = torch.stack([plus, dot, plus])
    cross3d = torch.stack([dot, plus, dot])
    pd = torch.randint(0, D - 2, (n,), generator=g)
    py = torch.randint(0, H - 2, (n,), generator=g)
    px = torch.randint(0, W - 2, (n,), generator=g)
    for i in range(n):
        x[i, 0, pd[i] : pd[i] + 3, py[i] : py[i] + 3, px[i] : px[i] + 3] = (
            cross3d if y[i] == 1 else spindle
        )
    dev = torch.device(device) if device else None
    return (x.to(dev), y.long().to(dev)) if dev else (x, y.long())


# --------------------------------------------------------------------------------------
# Dense prediction (semantic segmentation)
# --------------------------------------------------------------------------------------
SCENE_CLASSES = ("sky", "building", "tree", "road")


def make_segmentation_shapes(
    n: int, size: int = 16, seed: Optional[int] = 0, device=None
) -> Tuple[Tensor, Tensor]:
    """Toy dense-prediction task: label every pixel ``background`` / ``disc`` / ``ring``.

    Two solid discs and two rings of radius 2-3 are stamped into a ``size x size`` Boolean
    image. Disc interiors and ring interiors look identical on their own, so the classes are
    only separable from a pixel's *neighbourhood* — which is exactly what a dense Tsetlin
    machine gets to see, and what a per-pixel lookup cannot solve.

    Returns ``(n, 1, size, size)`` Boolean images and ``(n, size, size)`` long label maps
    with classes ``0 = background, 1 = disc, 2 = ring``.
    """
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    x = torch.zeros(n, 1, size, size, dtype=torch.bool)
    y = torch.zeros(n, size, size, dtype=torch.long)
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    for i in range(n):
        for cls in (1, 2):
            for _ in range(2):
                r = int(torch.randint(2, 4, (1,), generator=g))
                cy = int(torch.randint(r + 1, size - r - 1, (1,), generator=g))
                cx = int(torch.randint(r + 1, size - r - 1, (1,), generator=g))
                d2 = (yy - cy) ** 2 + (xx - cx) ** 2
                solid = d2 <= r * r
                shape = solid if cls == 1 else (solid & (d2 > (r - 1) ** 2))
                x[i, 0] |= shape
                y[i][solid] = cls
    dev = torch.device(device) if device else None
    return (x.to(dev), y.to(dev)) if dev else (x, y)


def make_scenes(
    n: int,
    size: Union[int, Tuple[int, int]] = 32,
    seed: Optional[int] = 0,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[Tensor, Tensor]:
    """Synthetic CamVid-like street scenes for semantic segmentation.

    Generates the properties that make CamVid hard rather than the photographs themselves
    (which are not redistributable): a wavy **horizon**, a large contiguous **sky**,
    **buildings** standing on the horizon, **trees**, and a **road**, with per-class texture
    (window grids, foliage noise, lane markings) and a global illumination jitter so that the
    classes are not separable by colour alone. Class frequencies are heavily imbalanced, as
    in CamVid.

    Args:
        n: number of scenes.
        size: ``H`` or ``(H, W)``.
        seed: RNG seed (``None`` = unseeded).
        device: device for the returned tensors.

    Returns:
        ``(rgb, labels)`` with ``rgb`` float ``(n, 3, H, W)`` in ``[0, 1]`` and ``labels``
        long ``(n, H, W)`` indexing :data:`SCENE_CLASSES`
        (``0 = sky, 1 = building, 2 = tree, 3 = road``).

    Booleanize the images before handing them to a model, for example with
    :class:`~torchtsetlin.data.ColorThermometerEncoder`, which keeps the ordering between
    intensity levels that a plain threshold would throw away.
    """
    SKY, BUILDING, TREE, ROAD = 0, 1, 2, 3
    H, W = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    if H < 12 or W < 12:
        raise ValueError("scenes need to be at least 12x12")
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    rgb = torch.zeros(n, 3, H, W)
    lab = torch.full((n, H, W), ROAD, dtype=torch.long)
    xs = torch.arange(W).float()
    rows = torch.arange(H).unsqueeze(1)
    base = {
        SKY: (120, 160, 215),
        BUILDING: (150, 145, 135),
        TREE: (70, 120, 65),
        ROAD: (95, 95, 100),
    }
    two_pi = 2 * math.pi

    def rint(lo: int, hi: int) -> int:
        return int(torch.randint(lo, max(lo + 1, hi), (1,), generator=g))

    for i in range(n):
        h0 = rint(H // 3, H // 2)
        amp = float(torch.rand(1, generator=g)) * 2.0
        phase = float(torch.rand(1, generator=g)) * two_pi
        horizon = (h0 + amp * torch.sin(xs / W * two_pi + phase)).round().long().clamp(2, H - 4)
        lab[i] = torch.where(rows < horizon.unsqueeze(0), SKY, ROAD)

        for cls, count, wlo, whi, hlo, hhi in (
            (BUILDING, rint(1, 4), 3, 9, 4, 12),
            (TREE, rint(0, 3), 3, 6, 4, 9),
        ):
            for _ in range(count):
                bw = rint(wlo, whi)
                bx = rint(0, max(1, W - bw))
                bh = rint(hlo, hhi)
                top = max(0, int(horizon[bx : bx + bw].min()) - bh)
                lab[i, top : int(horizon[bx : bx + bw].max()), bx : bx + bw] = cls

        for c, col in base.items():
            m = lab[i] == c
            for ch in range(3):
                rgb[i, ch][m] = col[ch]
        win = (torch.arange(H).view(-1, 1) % 3 == 0) & (torch.arange(W).view(1, -1) % 3 == 0)
        rgb[i][:, (lab[i] == BUILDING) & win] -= 45  # windows
        foliage = lab[i] == TREE
        if bool(foliage.any()):
            rgb[i][:, foliage] += torch.randn(3, int(foliage.sum()), generator=g) * 28
        lane = (
            (lab[i] == ROAD)
            & (torch.arange(W).view(1, -1) % 7 < 2)
            & (torch.arange(H).view(-1, 1) > H * 0.75)
        )
        rgb[i][:, lane] += 40  # lane markings
        rgb[i] += torch.randn(3, H, W, generator=g) * 10
        rgb[i] += float(torch.randn(1, generator=g)) * 18  # illumination
    rgb = rgb.clamp(0, 255) / 255.0
    dev = torch.device(device) if device else None
    return (rgb.to(dev), lab.to(dev)) if dev else (rgb, lab)
