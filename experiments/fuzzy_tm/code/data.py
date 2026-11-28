"""Booleanized datasets. The same arrays go to the prototype, to torchtsetlin and to Tsetlin.jl.

Five datasets are the arrays of `experiments/paper_experiments` (same split, same bits);
CIFAR-10 is built here (per-channel thermometer, see DECISIONS.md D5).

    python code/data.py            # build what is missing and print the table
"""
import pickle
import sys

import numpy as np
from common import CACHE, CIFAR_RAW, SHARED_DATA

SOURCES = {"xor": "B1", "bc": "B3", "mnist": "B4", "fmnist": "B8", "imdb": "B9"}
NAMES = list(SOURCES) + ["cifar10"]
CIFAR_LEVELS = (51, 102, 153, 204)          # 4 thermometer bits per colour value


def _cifar10():
    path = CACHE / "data" / "cifar10_t4.npz"
    if not path.exists():
        def batch(name):
            with open(CIFAR_RAW / name, "rb") as f:
                d = pickle.load(f, encoding="bytes")
            return d[b"data"], np.asarray(d[b"labels"], dtype=np.int64)
        parts = [batch(f"data_batch_{i}") for i in range(1, 6)]
        xtr, ytr = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        xte, yte = batch("test_batch")
        th = np.asarray(CIFAR_LEVELS, dtype=np.uint8)

        def bits(x):                         # (n, 3072) uint8 -> (n, 3072 * levels) bits
            return (x[:, :, None] > th[None, None, :]).reshape(len(x), -1).astype(np.uint8)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, x_train=bits(xtr), y_train=ytr, x_test=bits(xte), y_test=yte)
    return np.load(path)


def load(name: str, seed: int = 0):
    """-> x_train, y_train, x_test, y_test (uint8 bits (n, F), int64 labels 0..K-1).
    `seed` only selects the train/test split of the breast-cancer data (100 fixed splits)."""
    if name == "cifar10":
        d = _cifar10()
    else:
        d = np.load(SHARED_DATA / f"{SOURCES[name]}.npz")
    if name == "bc":
        m = d["train_mask"][seed % len(d["train_mask"])]
        out = d["x"][m], d["y"][m], d["x"][~m], d["y"][~m]
    else:
        out = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    xtr, ytr, xte, yte = out
    return (np.ascontiguousarray(xtr.reshape(len(xtr), -1), dtype=np.uint8), ytr.astype(np.int64),
            np.ascontiguousarray(xte.reshape(len(xte), -1), dtype=np.uint8), yte.astype(np.int64))


def subset(arrays, n_train, n_test):
    xtr, ytr, xte, yte = arrays
    return xtr[:n_train], ytr[:n_train], xte[:n_test], yte[:n_test]


def pack_words(x: np.ndarray) -> np.ndarray:
    """(n, F) bits -> (n, ceil(F / 64)) little-endian uint64: feature i is bit i % 64 of word
    i // 64, the layout of Julia's BitVector chunks. Padding bits are 0."""
    n, F = x.shape
    b = np.packbits(x, axis=1, bitorder="little")
    pad = (-b.shape[1]) % 8
    if pad:
        b = np.concatenate([b, np.zeros((n, pad), dtype=np.uint8)], axis=1)
    return np.ascontiguousarray(b).view("<u8")


if __name__ == "__main__":
    print(f"{'dataset':8} {'train':>6} {'test':>6} {'bits':>6} {'classes':>7} {'density':>8}")
    for name in sys.argv[1:] or NAMES:
        xtr, ytr, xte, yte = load(name)
        print(f"{name:8} {len(xtr):6d} {len(xte):6d} {xtr.shape[1]:6d} {len(np.unique(ytr)):7d} {xtr.mean():8.3f}")
