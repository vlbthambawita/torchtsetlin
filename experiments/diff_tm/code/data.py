"""Datasets of the diff_tm programme as Boolean arrays (x: (N, F) bool, y: int64).

xor      Noisy XOR, 12 features, 40 % label noise in training, noise-free test (the library's generator)
parity   4-bit parity among 8 features (the library's generator)
fmnist   flat Fashion-MNIST, adaptive Gaussian threshold (the library's encoder)
cifar10  flat CIFAR-10, 3-level colour thermometer, 45 000 / 5 000 / 10 000 (the reference programme's)
mnist    flat MNIST, pixel > 75 (benchmark B4 of experiments/paper_experiments, the bits behind the
         standard-machine reference of experiments/fuzzy_tm); cached in .cache/data/mnist.npz

``val=True`` holds the last 5 000 training examples of a fixed permutation out as a validation set.
"""
import importlib.util
from pathlib import Path

import numpy as np

from torchtsetlin.data import make_noisy_xor, make_parity

PROG = Path(__file__).resolve().parent.parent
CACHE = PROG / ".cache"
VAL = 5000


def _mnist():
    f = CACHE / "data" / "mnist.npz"
    if not f.exists():
        path = PROG.parent / "paper_experiments" / "code" / "prepare_data.py"
        spec = importlib.util.spec_from_file_location("pe_prepare_data", path)
        pd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pd)
        (xtr, ytr), (xte, yte) = pd.keras_mnist()
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, x_train=xtr.reshape(-1, 784) > 75, y_train=ytr, x_test=xte.reshape(-1, 784) > 75, y_test=yte)
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def _fmnist():
    """Flat Fashion-MNIST, adaptive Gaussian threshold (block 11, C 2) with the library's encoder: the
    bits of experiments/conv_fuzzy_tm. experiments/fuzzy_tm used OpenCV's threshold (98.4 % of the bits
    agree), so its records are not the reference here: the automata are trained again in this harness."""
    f = CACHE / "data" / "fmnist.npz"
    if not f.exists():
        import torch

        from torchtsetlin.data import AdaptiveThresholdEncoder
        path = PROG.parent / "paper_experiments" / "code" / "prepare_data.py"
        spec = importlib.util.spec_from_file_location("pe_prepare_data", path)
        pd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pd)
        (xtr, ytr), (xte, yte) = pd.keras_fashion_mnist()
        enc = AdaptiveThresholdEncoder(11, 2.0)
        bits = lambda x: torch.cat([enc(torch.as_tensor(np.ascontiguousarray(x[i:i + 5000])).float().unsqueeze(1))  # noqa: E731
                                    for i in range(0, len(x), 5000)]).reshape(len(x), -1).numpy()
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, x_train=bits(xtr), y_train=ytr, x_test=bits(xte), y_test=yte)
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def _cifar10():
    """Flat CIFAR-10 on the 3-level colour thermometer with the reference programme's validation split
    (experiments/cifar10_batch_clauses; the data of experiments/cifar10_fuzzy)."""
    import os
    os.environ.setdefault("CBC_CACHE", str(CACHE))
    path = PROG.parent / "cifar10_batch_clauses" / "code" / "common.py"
    spec = importlib.util.spec_from_file_location("cbc_common", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    d = ref.load_data("therm3")
    return {k: (d[k].reshape(len(d[k]), -1) if k.startswith("x") else d[k]) for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test")}


def _cifar_reference():
    import os
    os.environ.setdefault("CBC_CACHE", str(CACHE))
    path = PROG.parent / "cifar10_batch_clauses" / "code" / "common.py"
    spec = importlib.util.spec_from_file_location("cbc_common", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    return ref


def cifar_raw_train():
    """The raw training images, uint8 (45 000, 32, 32, 3), in the order of ``load("cifar10")["x_train"]``."""
    ref = _cifar_reference()
    raw = ref.load_raw()
    tr, _ = ref.split(raw["y_train"])
    return raw["x_train"][tr]


def therm_flat(x, levels=3):
    """uint8 (B, 32, 32, 3) tensor -> bool (B, 3 * levels * 1024): the reference's colour thermometer
    (``x >= k * 255 / (levels + 1)``, channel = colour * levels + level), flattened, on the device."""
    import torch
    th = torch.arange(1, levels + 1, device=x.device, dtype=torch.float32) * 255 / (levels + 1)
    bits = x.unsqueeze(-1).to(torch.float32) >= th                          # (B, H, W, 3, levels)
    return bits.flatten(3).permute(0, 3, 1, 2).reshape(x.shape[0], -1)


def augment(x, pad=4, flip=True):
    """Random crop after zero padding and a random horizontal flip of raw uint8 images (B, H, W, 3), a
    tensor on any device (the augmentation of experiments/conv_fuzzy_tm)."""
    import torch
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


def load(name, val=False):
    if name == "xor":
        xtr, ytr = make_noisy_xor(10000, n_features=12, noise=0.4, seed=0)
        xte, yte = make_noisy_xor(5000, n_features=12, noise=0.0, seed=1)
        d = dict(x_train=xtr.numpy(), y_train=ytr.numpy(), x_test=xte.numpy(), y_test=yte.numpy())
    elif name == "parity":
        xtr, ytr = make_parity(10000, n_bits=4, n_features=8, seed=0)
        xte, yte = make_parity(5000, n_bits=4, n_features=8, seed=1)
        d = dict(x_train=xtr.numpy(), y_train=ytr.numpy(), x_test=xte.numpy(), y_test=yte.numpy())
    elif name == "mnist":
        d = _mnist()
    elif name == "fmnist":
        d = _fmnist()
    elif name == "cifar10":                              # always with its own validation split
        d = _cifar10()
        return {k: (v.astype(bool) if k.startswith("x") else v.astype(np.int64)) for k, v in d.items()}
    else:
        raise KeyError(name)
    d = {k: (v.astype(bool) if k.startswith("x") else v.astype(np.int64)) for k, v in d.items()}
    if val:
        perm = np.random.default_rng(0).permutation(len(d["y_train"]))
        tr, va = perm[:-VAL], perm[-VAL:]
        d.update(x_val=d["x_train"][va], y_val=d["y_train"][va], x_train=d["x_train"][tr], y_train=d["y_train"][tr])
    return d


if __name__ == "__main__":
    for n in ("xor", "parity", "mnist", "fmnist"):
        d = load(n)
        print(n, d["x_train"].shape, d["x_test"].shape, "classes", int(d["y_train"].max()) + 1)
    try:
        d = load("cifar10")
        print("cifar10", d["x_train"].shape, d["x_val"].shape, d["x_test"].shape)
    except SystemExit as e:
        print("cifar10 not prepared yet:", e)
