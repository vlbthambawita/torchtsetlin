"""MNIST, Fashion-MNIST and CIFAR-10 as uint8 tensors (N, C, H, W), cached in .cache/data/<name>.pt.
The official training and test sets; nothing is held out (see DECISIONS D3)."""
import os
from pathlib import Path

import torch

PROG = Path(__file__).resolve().parent.parent
CACHE = PROG / ".cache" / "data"
ROOT = Path(os.environ.get("BC_DATA_ROOT", PROG.parent.parent / "data"))
DATASETS = ("mnist", "fmnist", "cifar10")


def load(name):
    f = CACHE / f"{name}.pt"
    if f.exists():
        return torch.load(f)
    import numpy as np
    import torchvision.datasets as D
    cls = {"mnist": D.MNIST, "fmnist": D.FashionMNIST, "cifar10": D.CIFAR10}[name]
    out = {}
    for split, train in (("train", True), ("test", False)):
        ds = cls(str(ROOT), train=train, download=True)
        x = torch.as_tensor(np.asarray(ds.data), dtype=torch.uint8)
        x = x.unsqueeze(1) if x.dim() == 3 else x.permute(0, 3, 1, 2).contiguous()
        out[f"x_{split}"], out[f"y_{split}"] = x, torch.as_tensor(np.asarray(ds.targets), dtype=torch.long)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(out, f)
    return out


def augment(x, pad, flip, gen):
    """Random crop after zero padding, and a random horizontal flip, on the uint8 batch: pixel
    values stay integers, so the encoders see real image values."""
    B, C, H, W = x.shape
    if pad:
        xp = torch.nn.functional.pad(x, (pad, pad, pad, pad))
        i = torch.randint(0, 2 * pad + 1, (B,), device=x.device, generator=gen)
        j = torch.randint(0, 2 * pad + 1, (B,), device=x.device, generator=gen)
        rows = (i.view(B, 1, 1, 1) + torch.arange(H, device=x.device).view(1, 1, H, 1)).expand(B, C, H, W + 2 * pad)
        cols = (j.view(B, 1, 1, 1) + torch.arange(W, device=x.device).view(1, 1, 1, W)).expand(B, C, H, W)
        x = xp.gather(2, rows).gather(3, cols)
    if flip:
        f = torch.rand(B, device=x.device, generator=gen) < 0.5
        x = torch.where(f.view(B, 1, 1, 1), x.flip(3), x)
    return x


if __name__ == "__main__":
    for n in DATASETS:
        d = load(n)
        print(n, tuple(d["x_train"].shape), tuple(d["x_test"].shape))
