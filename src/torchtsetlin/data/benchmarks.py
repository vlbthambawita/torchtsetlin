"""Benchmark datasets that download themselves on first use (issue #54).

The 15 benchmarks of TM-MCAF (Dumbre, Shende, Granmo and Jiao, "Pruning Redundant Literals
in Tsetlin Machines via Minimal Co-Firing Clauses", arXiv 2612.01468), with the paper's
Booleanization as the default:

| Class | Source (downloaded on first use) | Booleanization |
|---|---|---|
| `HIGGS` | OpenML 23512 | 10 quantile bins, one-hot |
| `Electricity` | OpenML 151 | 10 quantile bins, one-hot |
| `MagicTelescope` | OpenML 1120 | 10 quantile bins, one-hot |
| `PhishingWebsites` | OpenML 4534 | one-hot |
| `BayesianNetworkDataset` | bnlearn `pigs` / `hailfinder` networks, sampled locally | one-hot |
| `IMDB` | Keras `imdb.npz` | 5,000-word multi-hot |
| `Reuters` | Keras `reuters.npz` (10 most frequent topics) | 5,000-word multi-hot |
| `BooleanImageDataset` | torchvision MNIST, Fashion-MNIST, KMNIST | pixel > 75 |

Like torchvision datasets, the first use with ``download=True`` fetches the original files
into ``root/<Name>/raw/`` (each checked against a pinned SHA-256) and writes a processed
copy to ``root/<Name>/processed/``; later uses load the processed copy and never touch the
network. ``root`` defaults to ``$TORCHTSETLIN_DATA`` or ``./data``.

The Booleanization is always fitted on the training split, also for ``train=False``, so the
two splits share thresholds. ``x``/``targets`` hold the split; :meth:`tensors` returns them.
"""

from __future__ import annotations

import copy
import gzip
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from ._arff import read_arff
from ._bif import parse_bif
from ._download import default_root, download_url, sha256sum
from .encoders import QuantileOneHotEncoder

__all__ = [
    "HIGGS",
    "Electricity",
    "MagicTelescope",
    "PhishingWebsites",
    "BayesianNetworkDataset",
    "IMDB",
    "Reuters",
    "BooleanImageDataset",
    "stratified_split",
    "random_oversample",
]

Resource = Tuple[str, str, Optional[str]]  # (url, filename, sha256)


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------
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


# --------------------------------------------------------------------------------------
# User encoders
# --------------------------------------------------------------------------------------
def _has_fit(encoder: Any) -> bool:
    """``True`` when ``encoder.fit`` does real work (not the no-op of ``BooleanEncoder``)."""
    from .encoders import BooleanEncoder

    fit = getattr(type(encoder), "fit", None)
    return callable(fit) and fit is not BooleanEncoder.fit


def _fitted_copy(encoder: Any, train_input: Callable[[], Tensor]) -> Any:
    """A copy of ``encoder`` fitted on the training split (the caller's object is never
    changed, so one encoder can be passed to several datasets)."""
    enc = copy.deepcopy(encoder)
    if _has_fit(enc):
        enc.fit(train_input())
    return enc


def _as_bits(out: Any, who: str) -> Tensor:
    out = torch.as_tensor(out)
    if out.dtype != torch.bool:
        if not ((out == 0) | (out == 1)).all():
            raise TypeError(f"the encoder must return Boolean (or 0/1) values, got {out.dtype} for {who}")
        out = out.bool()
    return out


def _encode_rows(encoder: Any, n: int, rows: Callable[[int, int], Tensor], chunk: int, who: str) -> Tensor:
    """Apply ``encoder`` to ``rows(start, stop)`` in chunks and concatenate the Booleans."""
    parts = [_as_bits(encoder(rows(a, min(a + chunk, n))), who) for a in range(0, n, chunk)]
    if not parts:  # empty split: run one empty batch for the shape
        return _as_bits(encoder(rows(0, 0)), who)
    return torch.cat(parts)


def _generic_names(prefixes: List[str], width: int) -> List[str]:
    """``"col#k"`` names when every input column produced the same number of bits."""
    if prefixes and width % len(prefixes) == 0:
        per = width // len(prefixes)
        return [f"{p}#{k}" for p in prefixes for k in range(per)]
    return [f"bit{i}" for i in range(width)]


# --------------------------------------------------------------------------------------
# Base: download once, process once, load from the cache afterwards
# --------------------------------------------------------------------------------------
class _CachedDataset(Dataset):
    folder: str = ""
    resources: Tuple[Resource, ...] = ()

    x: Tensor
    targets: Tensor
    classes: List[str]
    feature_names: List[str]

    def __init__(self, root, download: bool) -> None:
        self.root = Path(root).expanduser() if root is not None else default_root()
        self.download = bool(download)

    @property
    def raw_folder(self) -> Path:
        return self.root / self.folder / "raw"

    @property
    def processed_folder(self) -> Path:
        return self.root / self.folder / "processed"

    def _fetch(self) -> None:
        """Make sure every raw file is present with the pinned checksum."""
        for url, fname, sha in self.resources:
            path = self.raw_folder / fname
            if path.exists() and (sha is None or sha256sum(path) == sha):
                continue
            if not self.download:
                raise RuntimeError(
                    f"Dataset not found or corrupted at {self.raw_folder}. "
                    "You can use download=True to download it"
                )
            download_url(url, path, sha)

    def _cached(self, filename: str, build: Callable[[], dict]) -> dict:
        path = self.processed_folder / filename
        if path.exists():
            return torch.load(path, weights_only=True)
        self._fetch()
        data = build()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=filename + ".", suffix=".part", dir=path.parent)
        os.close(fd)
        try:
            torch.save(data, tmp)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return data

    # ---- common Dataset surface
    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, i):
        return self.x[i], self.targets[i]

    def tensors(self) -> Tuple[Tensor, Tensor]:
        """``(x, targets)`` of this split, ready for ``model.update(x, y)``."""
        return self.x, self.targets

    @property
    def n_features(self) -> int:
        return int(self.x[0].numel())

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def _to(self, device) -> None:
        if device is not None:
            self.x = self.x.to(device)
            self.targets = self.targets.to(device)

    def __repr__(self) -> str:
        split = "train" if getattr(self, "train", True) else "test"
        return (f"{type(self).__name__}(split={split}, n={len(self)}, n_features={self.n_features}, "
                f"n_classes={self.n_classes}, root={str(self.root)!r})")


class _TableDataset(_CachedDataset):
    """Shared code of the tabular datasets: split, (over)sample, fit the encoder on train."""

    data: Tensor  # raw values of this split, (N, F) float32 (categorical columns as codes)
    columns: List[str]
    categories: List[Optional[List[str]]]
    encoder: Optional[QuantileOneHotEncoder]

    def _setup(self, table: dict, train: bool, booleanize: bool, n_bins: int, test_size: float,
               split_seed: int, oversample: bool, device, encoder: Any = None) -> None:
        if encoder is not None and not booleanize:
            raise ValueError("encoder= needs booleanize=True")
        x, y = table["x"], table["y"]
        self.train = bool(train)
        self.columns = list(table["columns"])
        self.categories = list(table["categories"])
        self.classes = list(table["classes"])
        tr, te = stratified_split(y, test_size, split_seed)
        idx = tr if train else te
        if train and oversample:
            idx = random_oversample(idx, y, split_seed)
        self.indices = idx
        self.data = x[idx]
        self.targets = y[idx]
        self.encoder = None
        self.categorical_encoder: Optional[QuantileOneHotEncoder] = None
        if booleanize and encoder is not None:
            self._setup_custom(x[tr], encoder)
        elif booleanize:
            cat = [c is not None for c in self.categories]
            enc = QuantileOneHotEncoder(n_bins, categorical=cat,
                                        n_categories=[len(c) for c in self.categories if c is not None])
            self.encoder = enc.fit(x[tr])
            self.x = enc(self.data)
            self.feature_names = enc.feature_names(self.columns, self.categories)
            self.feature_groups = enc.feature_groups()
        else:
            self.x = self.data
            self.feature_names = list(self.columns)
            self.feature_groups = torch.arange(len(self.columns))
        self._to(device)

    def _setup_custom(self, x_train: Tensor, encoder: Any) -> None:
        """``encoder`` on the numeric columns, categorical columns one-hot; on every column
        (as category codes) when there is no numeric column."""
        cat = torch.tensor([c is not None for c in self.categories], dtype=torch.bool)
        num = torch.nonzero(~cat).flatten()
        if num.numel():
            mine, rest = num, torch.nonzero(cat).flatten()
        else:
            mine, rest = torch.arange(len(self.columns)), torch.empty(0, dtype=torch.long)
        enc = _fitted_copy(encoder, lambda: x_train[:, mine])
        bits = _encode_rows(enc, len(self.data), lambda a, b: self.data[a:b, mine], 1 << 16, type(self).__name__)
        bits = bits.reshape(bits.shape[0], -1)
        names = [self.columns[j] for j in mine.tolist()]
        fn = getattr(enc, "feature_names", None)
        try:
            feat = list(fn(names)) if callable(fn) else []
        except Exception:  # an encoder whose names need other arguments
            feat = []
        if len(feat) != bits.shape[1]:
            feat = _generic_names(names, bits.shape[1])
        width = bits.shape[1]
        groups = (torch.repeat_interleave(mine, width // len(names)) if width % len(names) == 0
                  else torch.full((width,), -1, dtype=torch.long))
        parts = [bits]
        if rest.numel():
            sub_cats = [self.categories[j] for j in rest.tolist()]
            oh = QuantileOneHotEncoder(2, categorical=[True] * len(sub_cats),
                                       n_categories=[len(c) for c in sub_cats]).fit(x_train[:, rest])
            parts.append(oh(self.data[:, rest]))
            feat += oh.feature_names([self.columns[j] for j in rest.tolist()], sub_cats)
            groups = torch.cat([groups, rest[oh.feature_groups()]])
            self.categorical_encoder = oh
        self.encoder = enc
        self.x = torch.cat(parts, dim=1)
        self.feature_names = feat
        self.feature_groups = groups


# --------------------------------------------------------------------------------------
# OpenML tables
# --------------------------------------------------------------------------------------
_OPENML_ARGS = """Stratified 80/20 split with a fixed seed; numeric columns in 10 quantile bins and
    categorical columns one-hot encoded, fitted on the training split.

    Args:
        root: dataset root (default ``$TORCHTSETLIN_DATA`` or ``./data``).
        train: training split (``True``) or test split.
        download: download the ARFF file if it is not in ``root`` yet.
        booleanize: return Boolean features (``x``); ``False`` returns the raw values
            (categorical columns as codes) in ``x``.
        n_bins: quantile bins per numeric column.
        encoder: any encoder for the numeric columns instead of the quantile bins, e.g.
            ``ThermometerEncoder(8)`` or ``Binarizer(0.0)``. A copy is fitted on the training
            split (its ``fit`` gets ``(N, F)`` floats); categorical columns stay one-hot. A
            table with no numeric column gives the encoder every column as category codes.
        test_size: fraction of every class that goes to the test split.
        split_seed: seed of the split (and of the oversampling).
        oversample: random oversampling of the training split to balanced classes (as the
            paper does); ignored for the test split.
        device: device of ``x`` and ``targets``.
    """


class _OpenMLDataset(_TableDataset):
    """An OpenML dataset (dense ARFF file)."""

    base_url: str = "https://openml.org/data/v1/download/"
    openml_id: int = 0
    file_id: int = 0
    filename: str = ""
    sha256: str = ""
    target: str = ""
    drop: Tuple[str, ...] = ()

    def __init__(self, root=None, train: bool = True, download: bool = False, booleanize: bool = True,
                 n_bins: int = 10, test_size: float = 0.2, split_seed: int = 0, oversample: bool = False,
                 device=None, encoder: Any = None) -> None:
        super().__init__(root, download)
        self.resources = (
            (f"{self.base_url}{self.file_id}/{self.filename}", self.filename, self.sha256),
        )
        table = self._cached("table_v1.pt", self._build)
        self._setup(table, train, booleanize, n_bins, test_size, split_seed, oversample, device, encoder)

    def _build(self) -> dict:
        a = read_arff(self.raw_folder / self.filename)
        t = a.names.index(self.target)
        keep = [j for j, n in enumerate(a.names) if j != t and n not in self.drop]
        values = a.values
        ok = ~np.isnan(values[:, keep + [t]]).any(axis=1)  # rows with a missing value are dropped
        values = values[ok]
        return {
            "x": torch.as_tensor(values[:, keep], dtype=torch.float32),
            "y": torch.as_tensor(values[:, t], dtype=torch.long),
            "columns": [a.names[j].rstrip(":") for j in keep],
            "categories": [a.nominal[j] for j in keep],
            "classes": list(a.nominal[t]),
            "n_dropped_rows": int((~ok).sum()),
        }


class HIGGS(_OpenMLDataset):
    __doc__ = (
        "HIGGS (OpenML 23512): 98,050 collision events, 28 numeric features, signal vs "
        "background. The 9 rows with missing values are dropped.\n\n"
        + _OPENML_ARGS
    )
    folder = "HIGGS"
    openml_id, file_id, filename = 23512, 2063675, "higgs.arff"
    sha256 = "66f2054c7182d72471a5f6e10fd5e3acc0582a5043516905905ff55d2d705151"
    target = "class"


class Electricity(_OpenMLDataset):
    __doc__ = (
        "ELECTRICITY (OpenML 151): 45,312 half-hours of the Australian NSW electricity market, "
        "7 numeric features and the weekday, price UP vs DOWN.\n\n"
        + _OPENML_ARGS
    )
    folder = "Electricity"
    openml_id, file_id, filename = 151, 2419, "electricity.arff"
    sha256 = "2d86fbc74c69a5c04bcde0119bce280dd6d8efa0115987edc75b77ccf024d7f2"
    target = "class"


class MagicTelescope(_OpenMLDataset):
    __doc__ = (
        "MAGIC gamma telescope (OpenML 1120): 19,020 events, 10 numeric features, gamma vs "
        "hadron. OpenML's row-id column ``ID`` is dropped.\n\n"
        + _OPENML_ARGS
    )
    folder = "MagicTelescope"
    openml_id, file_id, filename = 1120, 54003, "MagicTelescope.arff"
    sha256 = "ff35972a47140925b0b698b3f0de8471d3d2f0ede19a553b2d3c58ba7caa19ee"
    target = "class:"
    drop = ("ID",)


class PhishingWebsites(_OpenMLDataset):
    __doc__ = (
        "Phishing websites (OpenML 4534): 11,055 websites, 30 categorical features, phishing "
        "(-1) vs legitimate (1). Every column is one-hot encoded (``n_bins`` is unused).\n\n"
        + _OPENML_ARGS
    )
    folder = "PhishingWebsites"
    openml_id, file_id, filename = 4534, 1798106, "PhishingWebsites.arff"
    sha256 = "3bcf93b1612306537ee2737751f1bac185b2a77886ab376644c3bf0c7f7cb3e6"
    target = "Result"


# --------------------------------------------------------------------------------------
# Bayesian networks (bnlearn), sampled locally
# --------------------------------------------------------------------------------------
class BayesianNetworkDataset(_TableDataset):
    """Predict one node of a bnlearn Bayesian network from all the others.

    The network (BIF file) is downloaded from the bnlearn repository; ``n_samples`` forward
    samples are drawn with ``sample_seed`` and cached, so the same arguments always give
    the same data. Every other node is an input, one-hot encoded over its states.

    The TM-MCAF paper uses the targets in :attr:`PAPER_TARGETS` and does not state how many
    samples it drew; 10,000 is this library's default.

    Args:
        network: ``"pigs"`` (441 nodes) or ``"hailfinder"`` (56 nodes).
        target: the node to predict, e.g. ``"WindFieldMt"``.
        n_samples: number of forward samples (before the split).
        sample_seed: seed of the sampling.
        encoder: an encoder for the state codes of all input nodes instead of the one-hot
            encoding (fitted on a copy, on the training split).
        Other arguments as for :class:`HIGGS`.
    """

    NETWORKS: Dict[str, Tuple[str, str]] = {
        "pigs": ("https://www.bnlearn.com/bnrepository/pigs/pigs.bif.gz",
                 "618c72433d8814e5197f78938e9ef75cf91dfb9a7463952682b3703c8eef68f1"),
        "hailfinder": ("https://www.bnlearn.com/bnrepository/hailfinder/hailfinder.bif.gz",
                       "efa122a88c4b550569ec821c7879bed9007f2b1e012e1ea52ea26069c7f26099"),
    }
    PAPER_TARGETS: Dict[str, Tuple[str, ...]] = {
        "pigs": ("p48124091", "p82265990", "p82154888"),
        "hailfinder": ("WindFieldMt", "CombMoisture", "CurPropConv"),
    }

    def __init__(self, network: str, target: str, root=None, train: bool = True, download: bool = False,
                 n_samples: int = 10_000, sample_seed: int = 0, booleanize: bool = True,
                 test_size: float = 0.2, split_seed: int = 0, oversample: bool = False, device=None,
                 encoder: Any = None) -> None:
        if network not in self.NETWORKS:
            raise ValueError(f"network must be one of {sorted(self.NETWORKS)}, got {network!r}")
        super().__init__(root, download)
        self.network, self.target = network, target
        self.folder = f"BayesianNetwork/{network}"
        url, sha = self.NETWORKS[network]
        self.resources = ((url, f"{network}.bif.gz", sha),)
        self.n_samples, self.sample_seed = int(n_samples), int(sample_seed)
        samples = self._cached(f"samples_n{self.n_samples}_seed{self.sample_seed}_v1.pt", self._build)
        variables: List[str] = samples["variables"]
        if target not in variables:
            raise ValueError(f"{target!r} is not a node of {network!r}")
        self.parents: Dict[str, List[str]] = samples["parents"]
        states: List[List[str]] = samples["states"]
        t = variables.index(target)
        keep = [j for j in range(len(variables)) if j != t]
        codes = samples["codes"].long()
        table = {
            "x": codes[:, keep].float(),
            "y": codes[:, t],
            "columns": [variables[j] for j in keep],
            "categories": [states[j] for j in keep],
            "classes": states[t],
        }
        self._setup(table, train, booleanize, 2, test_size, split_seed, oversample, device, encoder)

    def _build(self) -> dict:
        net = parse_bif(gzip.decompress((self.raw_folder / self.resources[0][1]).read_bytes()).decode())
        g = torch.Generator().manual_seed(self.sample_seed)
        return {
            "codes": net.sample(self.n_samples, generator=g),
            "variables": net.variables,
            "states": [net.states[v] for v in net.variables],
            "parents": net.parents,
        }

    def markov_blanket(self, node: Optional[str] = None) -> List[str]:
        """Markov blanket (parents, children, children's other parents) of ``node``
        (default: the target), the ground truth for the paper's Table 4 analysis."""
        v = self.target if node is None else node
        if v not in self.parents:
            raise KeyError(f"unknown node {v!r}")
        kids = [c for c, ps in self.parents.items() if v in ps]
        mb = set(self.parents[v]) | set(kids)
        for c in kids:
            mb |= set(self.parents[c])
        mb.discard(v)
        return [u for u in self.parents if u in mb]


# --------------------------------------------------------------------------------------
# Text (Keras preprocessed word-index files)
# --------------------------------------------------------------------------------------
_KERAS = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"


class _KerasText(_CachedDataset):
    """Shared code of :class:`IMDB` and :class:`Reuters`: the Keras ``load_data`` rules
    (shuffle with seed 113, start token 1, out-of-vocabulary token 2, word ranks shifted by
    3, every index ``>= num_words`` replaced by 2), then a multi-hot vector of length
    ``num_words`` per document."""

    npz: str = ""
    npz_sha256: str = ""
    index_json: str = ""
    index_sha256: str = ""

    base_url: str = _KERAS

    def _resources(self) -> Tuple[Resource, ...]:
        return ((self.base_url + self.npz, self.npz, self.npz_sha256),
                (self.base_url + self.index_json, self.index_json, self.index_sha256))

    @staticmethod
    def _keras_sequences(seqs, start_char: int = 1, index_from: int = 3):
        return [[start_char] + [int(w) + index_from for w in s] for s in seqs]

    @staticmethod
    def _pack(seqs: List[List[int]]) -> Tuple[Tensor, Tensor]:
        lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        flat = torch.tensor([w for s in seqs for w in s], dtype=torch.int32)
        return flat, lengths

    def _vocabulary(self) -> List[str]:
        index = json.loads((self.raw_folder / self.index_json).read_text())
        size = max(index.values()) + 3 + 1
        vocab = ["<unused>"] * size
        vocab[0], vocab[1], vocab[2] = "<pad>", "<start>", "<oov>"
        for word, rank in index.items():
            vocab[rank + 3] = word
        return vocab

    @staticmethod
    def _padded(tokens: Tensor, offsets: Tensor, lengths: Tensor, docs: Tensor) -> Tensor:
        """Documents ``docs`` as one ``(n, max_len)`` long tensor, padded with ``-1``."""
        width = int(lengths[docs].max()) if docs.numel() else 0
        out = torch.full((docs.numel(), width), -1, dtype=torch.long)
        for r, i in enumerate(docs.tolist()):
            o, n = int(offsets[i]), int(lengths[i])
            out[r, :n] = tokens[o: o + n]
        return out

    def _setup_text(self, tokens: Tensor, lengths: Tensor, labels: Tensor, num_words: int,
                    booleanize: bool, oversample: bool, seed: int, vocab: List[str], device,
                    encoder: Any = None, fit_on: Optional[Tuple[Tensor, Tensor]] = None) -> None:
        if encoder is not None and not booleanize:
            raise ValueError("encoder= needs booleanize=True")
        self.num_words = int(num_words)

        def cut(t: Tensor) -> Tensor:
            t = t.long()
            return torch.where(t < self.num_words, t, torch.full_like(t, 2))

        tokens = cut(tokens)
        offsets = torch.cumsum(lengths, 0) - lengths
        idx = torch.arange(labels.numel())
        if self.train and oversample:
            idx = random_oversample(idx, labels, seed)
        self.indices = idx
        self.targets = labels[idx]
        self._tokens, self._offsets, self._lengths = tokens, offsets, lengths
        self.feature_names = vocab[: self.num_words] + ["<unused>"] * max(0, self.num_words - len(vocab))
        self.encoder = None
        if booleanize and encoder is not None:
            ftok, flen = fit_on if fit_on is not None else (tokens, lengths)
            ftok = cut(ftok)
            foff = torch.cumsum(flen, 0) - flen
            enc = _fitted_copy(encoder, lambda: self._padded(ftok, foff, flen, torch.arange(flen.numel())))
            self.x = _encode_rows(enc, idx.numel(),
                                  lambda a, b: self._padded(tokens, offsets, lengths, idx[a:b]),
                                  1024, type(self).__name__)
            self.x = self.x.reshape(self.x.shape[0], -1)
            self.encoder = enc
            self.feature_names = [f"bit{i}" for i in range(self.x.shape[1])]
        elif booleanize:
            rows = torch.repeat_interleave(torch.arange(idx.numel()), lengths[idx])
            cols = torch.cat([tokens[offsets[i]: offsets[i] + lengths[i]] for i in idx.tolist()]) \
                if idx.numel() else torch.empty(0, dtype=torch.long)
            x = torch.zeros(idx.numel(), self.num_words, dtype=torch.bool)
            x[rows, cols] = True
            self.x = x
        else:
            self.x = None  # type: ignore[assignment]
        self._to_text(device)

    def _to_text(self, device) -> None:
        if device is not None:
            if self.x is not None:
                self.x = self.x.to(device)
            self.targets = self.targets.to(device)

    def sequence(self, i: int) -> Tensor:
        """Word indices of document ``i`` of this split (Keras convention, after the
        ``num_words`` cut)."""
        j = int(self.indices[i])
        o, n = int(self._offsets[j]), int(self._lengths[j])
        return self._tokens[o: o + n]

    def __getitem__(self, i):
        if self.x is None:
            return self.sequence(i), self.targets[i]
        return self.x[i], self.targets[i]

    @property
    def n_features(self) -> int:
        return int(self.x.shape[1]) if self.x is not None else self.num_words


class IMDB(_KerasText):
    """IMDB movie reviews, positive vs negative, as Keras ships them (``imdb.npz``, the
    word-index version of Maas et al. 2011): 25,000 training and 25,000 test reviews.

    ``x`` is the multi-hot vector over the ``num_words`` most frequent words (Keras indices:
    0 padding, 1 start, 2 out-of-vocabulary, ``rank + 3`` for words), as in TM-MCAF with
    ``num_words=5000``. :attr:`feature_names` gives the word of every position.

    Args:
        root, train, download, oversample, device: as for :class:`HIGGS`.
        num_words: vocabulary size (Keras ``num_words``).
        booleanize: ``False`` leaves ``x`` empty; items are then word-index sequences.
        encoder: an encoder instead of the multi-hot vector. It gets the word indices of a
            batch of documents as a ``(n, max_len)`` long tensor padded with ``-1`` (the input
            of ``HypervectorEncoder``) and must return ``(n, ...)`` Booleans; a copy is fitted
            on the training documents.
    """

    folder = "IMDB"
    npz, npz_sha256 = "imdb.npz", "69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f"
    index_json = "imdb_word_index.json"
    index_sha256 = "027313fe9a320280f3bf0fac5baf58c4a683cf39a7ed9c3d3d3912bde4284cf6"
    classes = ["negative", "positive"]

    def __init__(self, root=None, train: bool = True, download: bool = False, num_words: int = 5000,
                 booleanize: bool = True, oversample: bool = False, device=None, encoder: Any = None) -> None:
        super().__init__(root, download)
        self.train = bool(train)
        self.resources = self._resources()
        data = self._cached("imdb_v1.pt", self._build)
        part = "train" if train else "test"
        self._setup_text(data[f"{part}_tokens"], data[f"{part}_lengths"], data[f"{part}_labels"],
                         num_words, booleanize, oversample, 113, data["vocab"], device,
                         encoder, (data["train_tokens"], data["train_lengths"]))

    def _build(self) -> dict:
        # np.load needs allow_pickle for the ragged arrays; the file's SHA-256 was checked
        with np.load(self.raw_folder / self.npz, allow_pickle=True) as f:
            x_train, y_train, x_test, y_test = f["x_train"], f["y_train"], f["x_test"], f["y_test"]
        rng = np.random.RandomState(113)
        out: dict = {"vocab": self._vocabulary()}
        for part, xs, ys in (("train", x_train, y_train), ("test", x_test, y_test)):
            perm = np.arange(len(xs))
            rng.shuffle(perm)  # Keras shuffles the training then the test split, one RNG
            seqs = self._keras_sequences(xs[perm])
            out[f"{part}_tokens"], out[f"{part}_lengths"] = self._pack(seqs)
            out[f"{part}_labels"] = torch.as_tensor(ys[perm], dtype=torch.long)
        return out


class Reuters(_KerasText):
    """Reuters newswire topics as Keras ships them (``reuters.npz``: 11,228 newswires, 46
    topics), split as Keras does (shuffle with seed 113, first 80 % for training).

    ``top_classes=10`` (the default, as in TM-MCAF) keeps the 10 topics most frequent in the
    training split and relabels them ``0..9`` in increasing topic id; :attr:`topics` gives
    the original Keras topic ids. ``top_classes=None`` keeps all 46.

    Args:
        root, train, download, num_words, booleanize, oversample, device, encoder: as for
            :class:`IMDB` (the encoder is fitted on the training documents of the kept topics).
        top_classes: number of most frequent topics to keep, or ``None``.
        test_split: Keras ``test_split``.
    """

    folder = "Reuters"
    npz, npz_sha256 = "reuters.npz", "d6586e694ee56d7a4e65172e12b3e987c03096cb01eab99753921ef915959916"
    index_json = "reuters_word_index.json"
    index_sha256 = "9b56000edc4b34a32e89fd5a23b2605594682c74efcf7d8f4e2a5514b771e633"

    def __init__(self, root=None, train: bool = True, download: bool = False, num_words: int = 5000,
                 top_classes: Optional[int] = 10, test_split: float = 0.2, booleanize: bool = True,
                 oversample: bool = False, device=None, encoder: Any = None) -> None:
        super().__init__(root, download)
        self.train = bool(train)
        self.resources = self._resources()
        data = self._cached("reuters_v1.pt", self._build)
        tokens, lengths, labels = data["tokens"], data["lengths"], data["labels"]
        n_train = int(len(labels) * (1 - test_split))
        offsets = torch.cumsum(lengths, 0) - lengths
        if top_classes is not None:
            counts = torch.bincount(labels[:n_train])
            order = sorted(range(counts.numel()), key=lambda c: (-int(counts[c]), c))
            self.topics = sorted(order[: int(top_classes)])
        else:
            self.topics = sorted(torch.unique(labels).tolist())
        keep = torch.tensor(self.topics)

        def select(docs: Tensor) -> Tuple[Tensor, Tensor]:
            docs = docs[torch.isin(labels[docs], keep)]
            toks = [tokens[offsets[i]: offsets[i] + lengths[i]] for i in docs.tolist()]
            return (torch.cat(toks) if toks else torch.empty(0, dtype=tokens.dtype)), docs

        part = torch.arange(n_train) if train else torch.arange(n_train, len(labels))
        sel_tokens, part = select(part)
        remap = torch.full((int(labels.max()) + 1,), -1, dtype=torch.long)
        remap[keep] = torch.arange(len(self.topics))
        self.classes = [f"topic {t}" for t in self.topics]
        fit_on = None
        if encoder is not None:
            fit_tokens, fit_docs = select(torch.arange(n_train))
            fit_on = (fit_tokens, lengths[fit_docs])
        self._setup_text(sel_tokens, lengths[part], remap[labels[part]], num_words, booleanize,
                         oversample, 113, data["vocab"], device, encoder, fit_on)

    def _build(self) -> dict:
        # np.load needs allow_pickle for the ragged arrays; the file's SHA-256 was checked
        with np.load(self.raw_folder / self.npz, allow_pickle=True) as f:
            xs, ys = f["x"], f["y"]
        perm = np.arange(len(xs))
        np.random.RandomState(113).shuffle(perm)
        tokens, lengths = self._pack(self._keras_sequences(xs[perm]))
        return {"tokens": tokens, "lengths": lengths, "labels": torch.as_tensor(ys[perm], dtype=torch.long),
                "vocab": self._vocabulary()}


# --------------------------------------------------------------------------------------
# Images (torchvision back end)
# --------------------------------------------------------------------------------------
class BooleanImageDataset(_CachedDataset):
    """MNIST, Fashion-MNIST or KMNIST, thresholded to one bit per pixel.

    torchvision downloads and caches the images (``root/MNIST``, ``root/FashionMNIST``,
    ``root/KMNIST``); install the ``vision`` extra. A pixel is ``True`` when its 8-bit
    intensity is above ``threshold`` (75 in TM-MCAF).

    Args:
        name: ``"mnist"``, ``"fashion-mnist"`` or ``"kmnist"``.
        split: ``"official"`` (60,000 / 10,000) or ``"paper"``: all 70,000 images, stratified
            80/20 with ``split_seed`` (TM-MCAF lists only IMDB and REUTERS as using their
            native split).
        flatten: ``x`` as ``(N, 784)`` (or the encoder's output flattened per image)
            instead of ``(N, 1, 28, 28)``.
        encoder: an encoder instead of the threshold, e.g. ``AdaptiveThresholdEncoder(11, 2.0)``
            or ``ThermometerEncoder(8, strategy="uniform", value_range=(0, 1))``. It gets float images
            ``(n, 1, 28, 28)`` scaled to ``[0, 1]`` and must return ``(n, ...)`` Booleans; a
            copy is fitted on the training images. ``threshold`` is then unused.
        Other arguments as for :class:`HIGGS`.
    """

    _CLASSES = {"mnist": "MNIST", "fashion-mnist": "FashionMNIST", "kmnist": "KMNIST"}

    def __init__(self, name: str, root=None, train: bool = True, download: bool = False,
                 threshold: int = 75, split: str = "official", test_size: float = 0.2, split_seed: int = 0,
                 oversample: bool = False, flatten: bool = False, device=None, encoder: Any = None) -> None:
        key = name.lower()
        if key not in self._CLASSES:
            raise ValueError(f"name must be one of {sorted(self._CLASSES)}, got {name!r}")
        if split not in ("official", "paper"):
            raise ValueError("split must be 'official' or 'paper'")
        super().__init__(root, download)
        self.name, self.train = key, bool(train)
        try:
            from torchvision import datasets as tvd
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("BooleanImageDataset needs torchvision: pip install 'torchtsetlin[vision]'") from e
        cls = getattr(tvd, self._CLASSES[key])

        def part(is_train: bool):
            try:
                ds = cls(root=str(self.root), train=is_train, download=self.download)
            except RuntimeError as e:
                raise RuntimeError(f"{e} (torchvision {cls.__name__} under {self.root})") from e
            return torch.as_tensor(np.asarray(ds.data)), torch.as_tensor(np.asarray(ds.targets)).long(), ds.classes

        if split == "official":
            data, targets, classes = part(self.train)
            idx = torch.arange(targets.numel())
            y_all = targets

            def train_images() -> Tensor:
                return data if self.train else part(True)[0]
        else:
            d1, t1, classes = part(True)
            d2, t2, _ = part(False)
            data, y_all = torch.cat([d1, d2]), torch.cat([t1, t2])
            tr, te = stratified_split(y_all, test_size, split_seed)
            idx = tr if self.train else te

            def train_images() -> Tensor:
                return data[tr]
        if self.train and oversample:
            idx = random_oversample(idx, y_all, split_seed)
        self.indices = idx
        self.data = data[idx]
        self.targets = y_all[idx]
        self.classes = list(classes)
        h, w = self.data.shape[1:]
        self.encoder = None
        if encoder is None:
            x = self.data > int(threshold)
            self.x = x.reshape(x.shape[0], -1) if flatten else x.unsqueeze(1)
            self.feature_names = [f"pixel({r},{c})" for r in range(h) for c in range(w)]
        else:
            def scaled(images: Tensor) -> Tensor:
                return images.unsqueeze(1).float() / 255.0

            enc = _fitted_copy(encoder, lambda: scaled(train_images()))
            x = _encode_rows(enc, len(self.data), lambda a, b: scaled(self.data[a:b]), 10_000, self.name)
            self.x = x.reshape(x.shape[0], -1) if flatten else x
            self.encoder = enc
            self.feature_names = [f"bit{i}" for i in range(int(x[0].numel()) if len(x) else 0)]
        self._to(device)
