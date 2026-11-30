"""Datasets of the conv_fuzzy_tm programme, cached in .cache/data/<name>.npz as Boolean images.

mnist    28x28, pixel >= 75 (pyTsetlinMachine's convolutional MNIST demo; benchmark B7 of
         experiments/paper_experiments)
fmnist   28x28, adaptive Gaussian threshold, block 11, C 2, with torchtsetlin's
         AdaptiveThresholdEncoder (the demo uses OpenCV's; the two agree on 98.4 % of the bits,
         and every model here is trained on the same array)
cifar10  the reference programme's arrays (experiments/cifar10_batch_clauses): 8-level colour
         thermometer (24, 32, 32), its 45 000 / 5 000 validation split

Raw MNIST / Fashion-MNIST come from the files Keras uses (downloaded by paper_experiments'
prepare_data.py into its own cache). ``python code/data.py`` builds everything.
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import torch

PROG = Path(__file__).resolve().parent.parent
CACHE = PROG / ".cache"
os.environ.setdefault("CBC_CACHE", str(CACHE))
VAL = 5000                                   # MNIST / Fashion-MNIST: held out of training where a job asks for it


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cifar_reference():
    return _module(PROG.parent / "cifar10_batch_clauses" / "code" / "common.py", "cbc_common")


def _build(name):
    pd = _module(PROG.parent / "paper_experiments" / "code" / "prepare_data.py", "pe_prepare_data")
    if name == "mnist":
        (xtr, ytr), (xte, yte) = pd.keras_mnist()
        return dict(x_train=xtr >= 75, y_train=ytr, x_test=xte >= 75, y_test=yte)
    from torchtsetlin.data import AdaptiveThresholdEncoder
    (xtr, ytr), (xte, yte) = pd.keras_fashion_mnist()
    enc = AdaptiveThresholdEncoder(11, 2.0)
    f = lambda x: torch.cat([enc(torch.as_tensor(np.ascontiguousarray(x[i:i + 5000])).float().unsqueeze(1)).squeeze(1)  # noqa: E731
                             for i in range(0, len(x), 5000)]).numpy()
    return dict(x_train=f(xtr), y_train=ytr, x_test=f(xte), y_test=yte)


def load(name, val=False):
    """Boolean arrays: x (N, Z, H, W), y. With ``val`` the last 5 000 training images of a fixed
    permutation are the validation set (MNIST / Fashion-MNIST); CIFAR-10 always has its own."""
    if name == "cifar10":
        d = cifar_reference().load_data("therm8")
        return {k: d[k] for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test")}
    f = CACHE / "data" / f"{name}.npz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        d = _build(name)
        np.savez_compressed(f, **{k: np.asarray(v) for k, v in d.items()})
    with np.load(f) as z:
        d = {k: z[k] for k in z.files}
    out = dict(x_train=d["x_train"][:, None].astype(bool), y_train=d["y_train"].astype(np.int64),
               x_test=d["x_test"][:, None].astype(bool), y_test=d["y_test"].astype(np.int64))
    if val:
        perm = np.random.default_rng(0).permutation(len(out["y_train"]))
        tr, va = perm[:-VAL], perm[-VAL:]
        out.update(x_val=out["x_train"][va], y_val=out["y_train"][va], x_train=out["x_train"][tr], y_train=out["y_train"][tr])
    return out


def cifar_raw_train():
    """The raw training images, uint8 (45 000, 32, 32, 3), in the order of ``load("cifar10")["x_train"]``."""
    ref = cifar_reference()
    raw = ref.load_raw()
    tr, _ = ref.split(raw["y_train"])
    return raw["x_train"][tr]


def therm_encode(x: torch.Tensor, levels: int = 8) -> torch.Tensor:
    """uint8 (B, 32, 32, 3) -> bool (B, 3 * levels, 32, 32): the reference's colour thermometer
    (``x >= k * 255 / (levels + 1)``, channel = colour * levels + level) on the device."""
    th = torch.arange(1, levels + 1, device=x.device, dtype=torch.float32) * 255 / (levels + 1)
    bits = x.unsqueeze(-1).to(torch.float32) >= th                          # (B, H, W, 3, levels)
    return bits.flatten(3).permute(0, 3, 1, 2).contiguous()


def augment(x: torch.Tensor, pad: int = 4, flip: bool = True) -> torch.Tensor:
    """Random crop after zero padding and a random horizontal flip of raw uint8 images (B, H, W, 3)."""
    B, H, W, _ = x.shape
    if pad:
        xp = torch.zeros(B, H + 2 * pad, W + 2 * pad, 3, dtype=x.dtype, device=x.device)
        xp[:, pad:pad + H, pad:pad + W] = x
        i = torch.randint(0, 2 * pad + 1, (B, 1, 1), device=x.device)
        j = torch.randint(0, 2 * pad + 1, (B, 1, 1), device=x.device)
        rows = (i + torch.arange(H, device=x.device).view(1, H, 1)).expand(B, H, W)
        cols = (j + torch.arange(W, device=x.device).view(1, 1, W)).expand(B, H, W)
        x = xp[torch.arange(B, device=x.device).view(B, 1, 1), rows, cols]
    if flip:
        f = torch.rand(B, device=x.device) < 0.5
        x = torch.where(f.view(B, 1, 1, 1), x.flip(2), x)
    return x


if __name__ == "__main__":
    for n in ("mnist", "fmnist"):
        d = load(n)
        print(n, d["x_train"].shape, d["x_test"].shape, f"{d['x_train'].mean():.3f} of the bits set")
    try:
        d = load("cifar10")
        print("cifar10", d["x_train"].shape, d["x_val"].shape, d["x_test"].shape)
    except SystemExit as e:
        print("cifar10 not prepared yet:", e)
