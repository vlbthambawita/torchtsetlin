"""Datasets of the diff_tm programme as Boolean arrays (x: (N, F) bool, y: int64).

xor      Noisy XOR, 12 features, 40 % label noise in training, noise-free test (the library's generator)
parity   4-bit parity among 8 features (the library's generator)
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
    else:
        raise KeyError(name)
    d = {k: (v.astype(bool) if k.startswith("x") else v.astype(np.int64)) for k, v in d.items()}
    if val:
        perm = np.random.default_rng(0).permutation(len(d["y_train"]))
        tr, va = perm[:-VAL], perm[-VAL:]
        d.update(x_val=d["x_train"][va], y_val=d["y_train"][va], x_train=d["x_train"][tr], y_train=d["y_train"][tr])
    return d


if __name__ == "__main__":
    for n in ("xor", "parity", "mnist"):
        d = load(n)
        print(n, d["x_train"].shape, d["x_test"].shape, "classes", int(d["y_train"].max()) + 1)
