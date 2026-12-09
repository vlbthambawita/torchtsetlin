"""Benchmark datasets that download on first use (issue #54).

Every test serves tiny fake files from a temporary directory through ``file://`` URLs, so
the real download code runs but CI never touches the network. Set
``TORCHTSETLIN_NETWORK_TESTS=1`` to also run the real downloads at the end.
"""

import gzip
import hashlib
import json
import os
import warnings

import numpy as np
import pytest
import torch

import torchtsetlin as tt
from torchtsetlin.data.encoders import QuantileOneHotEncoder
from torchtsetlin.datasets import benchmarks as B
from torchtsetlin.datasets._arff import read_arff
from torchtsetlin.datasets._bif import parse_bif
from torchtsetlin.datasets._download import download_url


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------- download helper
def test_download_url_checks_the_checksum_and_leaves_nothing_behind(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"hello")
    dst = tmp_path / "out" / "file.bin"
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        download_url(src.as_uri(), dst, "0" * 64)
    assert not dst.exists() and list(dst.parent.iterdir()) == []
    assert download_url(src.as_uri(), dst, _sha(src)).read_bytes() == b"hello"


# ---------------------------------------------------------------------- ARFF + OpenML
ARFF = """% comment
@relation fake
@attribute 'num a' numeric
@attribute size: real
@attribute colour {red, 'dark blue', green}
@attribute class {no,yes}
@data
"""


def _fake_arff(path, n=60, missing_row=True):
    g = np.random.default_rng(0)
    rows = []
    for i in range(n):
        colour = ["red", "'dark blue'", "green"][i % 3]
        rows.append(f"{g.normal():.4f},{i},{colour},{'yes' if i % 4 == 0 else 'no'}")
    if missing_row:
        rows.append("?,1,red,no")
    path.write_text(ARFF + "\n".join(rows) + "\n")


def test_read_arff_handles_quotes_nominals_and_missing_values(tmp_path):
    p = tmp_path / "f.arff"
    _fake_arff(p, n=6)
    a = read_arff(p)
    assert a.names == ["num a", "size:", "colour", "class"]
    assert a.nominal[2] == ["red", "dark blue", "green"] and a.nominal[0] is None
    assert a.values.shape == (7, 4) and a.values[1, 2] == 1.0 and np.isnan(a.values[-1, 0])


def test_read_arff_keeps_commas_and_percent_signs_inside_quoted_categories(tmp_path):
    # issue #64: the nominal declaration was split on every comma
    p = tmp_path / "q.arff"
    p.write_text(
        "@relation r\n"
        "@attribute c {'a,b', c, \"50%, more\"}\n"
        "@attribute n numeric\n"
        "@data\n"
        "'a,b',1\n"
        "c,2\n"
        "\"50%, more\",3\n"
    )
    a = read_arff(p)
    assert a.nominal == [["a,b", "c", "50%, more"], None]
    assert a.values.tolist() == [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
    # a comment is a line that begins with %: a % later in a line is content
    p.write_text("@relation r\n@attribute n numeric % unit: cm\n@data\n1\n")
    with pytest.raises(ValueError, match="unsupported ARFF attribute type"):
        read_arff(p)


class _FakeOpenML(B._OpenMLDataset):
    folder = "FakeOpenML"
    file_id, filename = 7, "fake.arff"
    target = "class"
    drop = ("size:",)


@pytest.fixture
def fake_openml(tmp_path, monkeypatch):
    server = tmp_path / "server"
    (server / "7").mkdir(parents=True)
    _fake_arff(server / "7" / "fake.arff")
    monkeypatch.setattr(_FakeOpenML, "base_url", server.as_uri() + "/")
    monkeypatch.setattr(_FakeOpenML, "sha256", _sha(server / "7" / "fake.arff"))
    return tmp_path / "root"


def test_openml_dataset_downloads_once_then_reads_the_cache(fake_openml, monkeypatch):
    root = fake_openml
    with pytest.raises(RuntimeError, match="download=True"):
        _FakeOpenML(root)
    tr = _FakeOpenML(root, download=True)
    assert (root / "FakeOpenML" / "raw" / "fake.arff").exists()
    assert (root / "FakeOpenML" / "processed" / "table_v1.pt").exists()

    def no_network(*a, **k):
        raise AssertionError("downloaded again")

    monkeypatch.setattr(B, "download_url", no_network)
    te = _FakeOpenML(root, train=False, download=True)
    # the missing-value row is dropped, the target and the dropped column are not features
    assert len(tr) + len(te) == 60 and tr.columns == ["num a", "colour"]
    assert tr.classes == ["no", "yes"] and tr.categories[1] == ["red", "dark blue", "green"]
    # one bit per bin of "num a" and one per colour; exactly one bit per column is set
    assert tr.x.dtype == torch.bool and (tr.x.sum(dim=1) == 2).all()
    assert tr.feature_names[-3:] == ["colour=red", "colour=dark blue", "colour=green"]
    assert tr.feature_groups.tolist().count(1) == 3
    # the test split reuses the training thresholds
    assert torch.equal(te.encoder.edges, tr.encoder.edges)
    raw = _FakeOpenML(root, booleanize=False)
    assert raw.x.dtype == torch.float32 and raw.x.shape == (len(tr), 2)


def test_openml_dataset_rejects_a_corrupted_raw_file(fake_openml):
    root = fake_openml
    raw = root / "FakeOpenML" / "raw"
    raw.mkdir(parents=True)
    (raw / "fake.arff").write_text("tampered")
    with pytest.raises(RuntimeError, match="corrupted"):
        _FakeOpenML(root)
    _FakeOpenML(root, download=True)  # download=True replaces it
    assert "tampered" not in (raw / "fake.arff").read_text()


def test_oversampling_balances_only_the_training_split(fake_openml):
    tr = _FakeOpenML(fake_openml, download=True, oversample=True)
    te = _FakeOpenML(fake_openml, train=False, oversample=True)
    counts = torch.bincount(tr.targets)
    assert counts[0] == counts[1]
    assert torch.bincount(te.targets).tolist() != [len(te) // 2] * 2


# ---------------------------------------------------------------------- splits, encoder
def test_stratified_split_is_seeded_and_stratified():
    y = torch.arange(10) % 2
    tr, te = tt.data.stratified_split(y, 0.2, seed=0)
    assert tr.tolist() == [0, 1, 2, 3, 4, 5, 6, 9] and te.tolist() == [7, 8]  # pinned
    y = torch.tensor([0] * 70 + [1] * 30)
    tr, te = tt.data.stratified_split(y, 0.2, seed=3)
    assert torch.bincount(y[te]).tolist() == [14, 6]
    assert set(tr.tolist()).isdisjoint(te.tolist()) and len(tr) + len(te) == 100


def test_stratified_split_warns_when_a_class_misses_a_split():
    # issue #62: round(0.2 * 2) = 0, class 1 had no test sample and nothing said so
    y = torch.tensor([0] * 10 + [1] * 2)
    with pytest.warns(UserWarning, match=r"1 class\(es\) have no test sample at test_size=0.2.*: 1$"):
        tr, te = tt.data.stratified_split(y, 0.2, seed=0)
    assert y[te].bincount(minlength=2).tolist() == [2, 0] and y[tr].bincount().tolist() == [8, 2]
    with pytest.warns(UserWarning, match="have no training sample"):
        tt.data.stratified_split(torch.tensor([0] * 10 + [1]), 0.6, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # every class in both splits: silent, and the same indices
        tr2, te2 = tt.data.stratified_split(torch.tensor([0] * 10 + [1] * 5), 0.2, seed=0)
    assert tr2.numel() == 12 and te2.numel() == 3


def test_stratified_split_indices_are_those_of_0_9_0():
    y = torch.tensor([0, 1, 2] * 7 + [0, 0])
    tr, te = tt.data.stratified_split(y, 0.2, seed=0)
    assert te.tolist() == [0, 8, 13, 22]  # recorded with 0.9.0, before the warning was added


def test_random_oversample_tops_up_every_class():
    y = torch.tensor([0] * 8 + [1] * 2 + [2] * 5)
    idx = tt.data.random_oversample(torch.arange(15), y, seed=0)
    assert torch.bincount(y[idx]).tolist() == [8, 8, 8]
    assert idx[:15].tolist() == list(range(15))


def test_quantile_one_hot_matches_sklearn_bins():
    sk = pytest.importorskip("sklearn.preprocessing")
    import sklearn

    # 1.10 keeps an inner edge that equals the maximum (issue #67); older versions drop it
    if tuple(int(v) for v in sklearn.__version__.split(".")[:2]) < (1, 10):
        pytest.skip("QuantileOneHotEncoder follows the bins of scikit-learn >= 1.10")
    rng = np.random.default_rng(0)
    x = np.c_[rng.normal(size=500), rng.integers(0, 3, 500), rng.exponential(size=500),
              rng.integers(0, 30, 500)].astype(np.float32)
    test = (rng.normal(size=(200, 4)) * 5).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "bins whose width are too small are removed"
        ref = sk.KBinsDiscretizer(10, encode="ordinal", strategy="quantile", subsample=None,
                                  quantile_method="linear").fit(x)
    enc = QuantileOneHotEncoder(10).fit(x)
    assert (enc.bins(x).numpy() == ref.transform(x)).all()
    assert (enc.bins(test).numpy() == ref.transform(test)).all()
    assert enc.n_out.tolist() == [len(e) - 1 for e in ref.bin_edges_]


def test_quantile_one_hot_keeps_a_bin_for_the_maximum():
    # issue #67, without scikit-learn: the quantiles of this column are
    # [0 0 0 0 1 1 1 2 2 2 2]; the inner edge 2 equals the maximum and must stay
    x = torch.tensor([0.0] * 32 + [1.0] * 33 + [2.0] * 35).unsqueeze(1)
    enc = QuantileOneHotEncoder(10).fit(x)
    assert enc.n_out.tolist() == [3]
    assert enc.edges[0, :2].tolist() == [1.0, 2.0] and torch.isinf(enc.edges[0, 2:]).all()
    assert enc.bins(torch.tensor([[-1.0], [0.0], [1.0], [1.5], [2.0], [9.0]])).flatten().tolist() == [0, 0, 1, 1, 2, 2]
    # a constant column is one bin, a continuous one keeps all of them
    assert QuantileOneHotEncoder(10).fit(torch.ones(50, 1)).n_out.tolist() == [1]
    assert QuantileOneHotEncoder(10).fit(torch.arange(100.0).unsqueeze(1)).n_out.tolist() == [10]


def test_quantile_one_hot_categorical_columns_names_and_reload():
    x = torch.tensor([[0.1, 0], [0.5, 2], [0.9, 1], [0.3, 1]])
    enc = QuantileOneHotEncoder(2, categorical=[False, True], n_categories=[4]).fit(x)
    out = enc(x)
    assert out.shape == (4, 2 + 4) and (out.sum(dim=1) == 2).all()
    assert enc.feature_names(["v", "c"], [None, ["a", "b", "c", "d"]])[2:] == ["c=a", "c=b", "c=c", "c=d"]
    assert enc.feature_groups().tolist() == [0, 0, 1, 1, 1, 1]
    fresh = QuantileOneHotEncoder(2)
    fresh.load_state_dict(enc.state_dict())
    assert torch.equal(fresh(x), out)
    with pytest.raises(ValueError, match="NaN"):
        QuantileOneHotEncoder(2).fit(torch.tensor([[float("nan")], [1.0]]))


# ---------------------------------------------------------------------- Bayesian networks
TOY_BIF = """network unknown {
}
variable A {
  type discrete [ 2 ] { a0, a1 };
}
variable B {
  type discrete [ 3 ] { b0, b1, b2 };
}
variable C {
  type discrete [ 2 ] { no, yes };
}
variable D {
  type discrete [ 2 ] { d0, d1 };
}
probability ( A ) {
  table 0.3, 0.7;
}
probability ( B ) {
  table 0.2, 0.5, 0.3;
}
probability ( C | A, B ) {
  (a0, b0) 0.9, 0.1;
  (a1, b0) 0.2, 0.8;
  (a0, b1) 0.5, 0.5;
  (a1, b1) 0.1, 0.9;
  (a0, b2) 0.6, 0.4;
  (a1, b2) 0.3, 0.7;
}
probability ( D | C ) {
  (no) 1.0, 0.0;
  (yes) 0.25, 0.75;
}
"""


def test_bif_forward_sampling_matches_the_exact_marginal():
    net = parse_bif(TOY_BIF)
    assert net.markov_blanket("A") == ["B", "C"] and net.markov_blanket("C") == ["A", "B", "D"]
    s = net.sample(200_000, generator=torch.Generator().manual_seed(0)).long()
    pa, pb = torch.tensor([0.3, 0.7]), torch.tensor([0.2, 0.5, 0.3])
    p_yes = sum(pa[a] * pb[b] * net.cpts["C"][a * 3 + b, 1] for a in range(2) for b in range(3))
    assert abs(s[:, 2].float().mean() - p_yes) < 0.005
    assert abs(s[:, 3].float().mean() - 0.75 * p_yes) < 0.005


@pytest.fixture
def toy_network(tmp_path, monkeypatch):
    gz = tmp_path / "server" / "toy.bif.gz"
    gz.parent.mkdir()
    gz.write_bytes(gzip.compress(TOY_BIF.encode()))
    monkeypatch.setitem(B.BayesianNetworkDataset.NETWORKS, "toy", (gz.as_uri(), _sha(gz)))
    return tmp_path / "root"


def test_bayesian_network_dataset_samples_once_and_one_hot_encodes(toy_network):
    d = tt.datasets.BayesianNetworkDataset("toy", "C", toy_network, download=True, n_samples=500)
    te = tt.datasets.BayesianNetworkDataset("toy", "C", toy_network, train=False, n_samples=500)
    assert len(d) + len(te) == 500 and d.classes == ["no", "yes"]
    assert d.columns == ["A", "B", "D"] and d.x.shape == (len(d), 2 + 3 + 2)
    assert (d.x.sum(dim=1) == 3).all()
    assert d.markov_blanket() == ["A", "B", "D"]
    again = tt.datasets.BayesianNetworkDataset("toy", "C", toy_network, n_samples=500)
    assert torch.equal(again.x, d.x)  # the samples are cached per (n_samples, seed)
    other = tt.datasets.BayesianNetworkDataset("toy", "C", toy_network, n_samples=500, sample_seed=1)
    assert not torch.equal(other.x, d.x)
    with pytest.raises(ValueError, match="not a node"):
        tt.datasets.BayesianNetworkDataset("toy", "Z", toy_network, n_samples=500)
    with pytest.raises(ValueError, match="network must be one of"):
        tt.datasets.BayesianNetworkDataset("nope", "C", toy_network)


# ---------------------------------------------------------------------- Keras text
def _keras_reference(xs, num_words):
    """keras.datasets ``load_data`` after the shuffle: start token, +3 offset, OOV cut."""
    return [[1] + [w + 3 if w + 3 < num_words else 2 for w in x] for x in xs]


def _object_array(seqs):
    out = np.empty(len(seqs), dtype=object)
    out[:] = [list(s) for s in seqs]
    return out


@pytest.fixture
def fake_keras(tmp_path, monkeypatch):
    server = tmp_path / "server"
    server.mkdir()
    g = np.random.default_rng(0)
    docs = [list(g.integers(1, 12, size=g.integers(1, 6))) for _ in range(40)]
    np.savez(server / "imdb.npz", x_train=_object_array(docs[:20]), y_train=np.arange(20) % 2,
             x_test=_object_array(docs[20:]), y_test=np.arange(20) % 2)
    labels = np.array([0] * 4 + [1] * 15 + [2] * 9 + [3] * 12)
    np.savez(server / "reuters.npz", x=_object_array(docs), y=labels)
    words = {f"w{r}": r for r in range(1, 12)}
    for name in ("imdb_word_index.json", "reuters_word_index.json"):
        (server / name).write_text(json.dumps(words))
    for cls, npz, index in ((tt.datasets.IMDB, "imdb.npz", "imdb_word_index.json"),
                            (tt.datasets.Reuters, "reuters.npz", "reuters_word_index.json")):
        monkeypatch.setattr(cls, "base_url", server.as_uri() + "/")
        monkeypatch.setattr(cls, "npz_sha256", _sha(server / npz))
        monkeypatch.setattr(cls, "index_sha256", _sha(server / index))
    return tmp_path / "root", docs, labels


def test_imdb_follows_the_keras_load_data_rules(fake_keras):
    root, docs, _ = fake_keras
    d = tt.datasets.IMDB(root, download=True, num_words=8)
    perm = np.arange(20)
    np.random.RandomState(113).shuffle(perm)  # Keras shuffles train with seed 113
    ref = _keras_reference([docs[i] for i in perm], 8)
    assert [d.sequence(i).tolist() for i in range(20)] == ref
    assert d.targets.tolist() == (perm % 2).tolist()
    for i, seq in enumerate(ref):
        assert set(torch.nonzero(d.x[i]).flatten().tolist()) == set(seq)
    assert d.feature_names[:6] == ["<pad>", "<start>", "<oov>", "<unused>", "w1", "w2"]
    assert d.n_features == 8 and d.x.shape == (20, 8)
    seqs = tt.datasets.IMDB(root, booleanize=False, num_words=8)
    assert seqs.x is None and seqs[0][0].tolist() == ref[0]


def test_reuters_keeps_the_most_frequent_training_topics(fake_keras):
    root, docs, labels = fake_keras
    perm = np.arange(40)
    np.random.RandomState(113).shuffle(perm)
    y = labels[perm]
    top = sorted(sorted(range(4), key=lambda c: (-int((y[:32] == c).sum()), c))[:2])
    d = tt.datasets.Reuters(root, download=True, top_classes=2, num_words=8)
    te = tt.datasets.Reuters(root, train=False, top_classes=2, num_words=8)
    assert d.topics == top and d.classes == [f"topic {t}" for t in top]
    keep = [i for i in range(32) if y[i] in top]
    assert d.targets.tolist() == [top.index(y[i]) for i in keep]
    assert [d.sequence(k).tolist() for k in range(len(keep))] == _keras_reference([docs[perm[i]] for i in keep], 8)
    assert len(te) == sum(1 for i in range(32, 40) if y[i] in top)
    assert len(tt.datasets.Reuters(root, top_classes=None, num_words=8)) == 32


# ---------------------------------------------------------------------- images (torchvision)
def _torchvision_datasets():
    # A torchvision built for another torch raises RuntimeError on import, not ImportError, and
    # AttributeError on a second attempt (the half-imported module stays in sys.modules).
    try:
        from torchvision import datasets
    except Exception as e:
        pytest.skip(f"torchvision unusable: {e}")
    return datasets


def test_boolean_image_dataset_thresholds_and_paper_split(monkeypatch, tmp_path):
    tvd = _torchvision_datasets()

    class FakeMNIST:
        def __init__(self, root, train, download):
            n = 50 if train else 20
            g = torch.Generator().manual_seed(int(train))
            self.data = torch.randint(0, 256, (n, 4, 4), dtype=torch.uint8, generator=g)
            self.targets = torch.arange(n) % 5
            self.classes = [str(c) for c in range(5)]

    monkeypatch.setattr(tvd, "MNIST", FakeMNIST)
    d = tt.datasets.BooleanImageDataset("mnist", tmp_path)
    assert d.x.shape == (50, 1, 4, 4) and torch.equal(d.x[:, 0], d.data > 75)
    flat = tt.datasets.BooleanImageDataset("mnist", tmp_path, train=False, flatten=True, threshold=200)
    assert flat.x.shape == (20, 16) and torch.equal(flat.x, flat.data.reshape(20, -1) > 200)
    tr = tt.datasets.BooleanImageDataset("mnist", tmp_path, split="paper")
    te = tt.datasets.BooleanImageDataset("mnist", tmp_path, split="paper", train=False)
    assert len(tr) == 55 and len(te) == 15 and torch.bincount(te.targets).tolist() == [3] * 5
    with pytest.raises(ValueError, match="name must be one of"):
        tt.datasets.BooleanImageDataset("svhn", tmp_path)


def test_boolean_image_dataset_returns_raw_images(monkeypatch, tmp_path):
    tvd = _torchvision_datasets()

    class FakeMNIST:
        def __init__(self, root, train, download):
            n = 50 if train else 20
            g = torch.Generator().manual_seed(int(train))
            self.data = torch.randint(0, 256, (n, 4, 4), dtype=torch.uint8, generator=g)
            self.targets = torch.arange(n) % 5
            self.classes = [str(c) for c in range(5)]

    monkeypatch.setattr(tvd, "MNIST", FakeMNIST)
    raw = tt.datasets.BooleanImageDataset("mnist", tmp_path, booleanize=False)
    assert raw.x.shape == (50, 1, 4, 4) and raw.x.dtype == torch.float32 and raw.encoder is None
    assert float(raw.x.min()) >= 0.0 and float(raw.x.max()) <= 1.0
    # raw pixels + the default threshold give exactly the Boolean dataset
    boolean = tt.datasets.BooleanImageDataset("mnist", tmp_path)
    assert torch.equal(raw.x * 255 > 75, boolean.x) and raw.feature_names == boolean.feature_names
    # an encoder fitted on the raw training images matches encoder= on the dataset
    enc = tt.data.ThermometerEncoder(2, flatten=True)
    te_raw = tt.datasets.BooleanImageDataset("mnist", tmp_path, train=False, booleanize=False)
    te_enc = tt.datasets.BooleanImageDataset("mnist", tmp_path, train=False, encoder=enc)
    assert torch.equal(tt.data.ThermometerEncoder(2, flatten=True).fit(raw.x)(te_raw.x), te_enc.x)
    flat = tt.datasets.BooleanImageDataset("mnist", tmp_path, flatten=True, booleanize=False)
    assert flat.x.shape == (50, 16) and flat.n_features == 16
    with pytest.raises(ValueError, match="booleanize=True"):
        tt.datasets.BooleanImageDataset("mnist", tmp_path, booleanize=False, encoder=enc)


# ---------------------------------------------------------------------- real downloads (opt-in)
@pytest.mark.skipif(os.environ.get("TORCHTSETLIN_NETWORK_TESTS") != "1",
                    reason="set TORCHTSETLIN_NETWORK_TESTS=1 to download the real datasets")
def test_real_downloads(tmp_path):
    assert len(tt.datasets.PhishingWebsites(tmp_path, download=True)) == 8844
    assert tt.datasets.BayesianNetworkDataset("hailfinder", "WindFieldMt", tmp_path, download=True).x.shape == (8000, 221)
    assert len(tt.datasets.Reuters(tmp_path, download=True)) == 7627


# ---------------------------------------------------------------------- encoder= argument
def test_tabular_encoder_takes_numeric_columns_and_keeps_categories_one_hot(fake_openml):
    root = fake_openml
    enc = tt.data.ThermometerEncoder(3)
    tr = _FakeOpenML(root, download=True, encoder=enc)
    te = _FakeOpenML(root, train=False, encoder=enc)
    assert not enc.is_fitted  # the caller's encoder is copied, never fitted in place
    assert tr.x.shape == (len(tr), 3 + 3) and te.x.shape == (len(te), 6)
    assert torch.equal(tr.encoder.thresholds, te.encoder.thresholds)  # fitted on the training split
    ref = tt.data.ThermometerEncoder(3).fit(tr.data[:, :1])
    assert torch.equal(tr.x[:, :3], ref(tr.data[:, :1])) and torch.equal(te.x[:, :3], ref(te.data[:, :1]))
    assert tr.feature_names[3:] == ["colour=red", "colour=dark blue", "colour=green"]
    assert tr.feature_names[0].startswith("num a>=") and tr.feature_groups.tolist() == [0, 0, 0, 1, 1, 1]
    with pytest.raises(ValueError, match="booleanize=True"):
        _FakeOpenML(root, booleanize=False, encoder=enc)


def test_all_categorical_tables_give_the_encoder_the_codes(toy_network):
    d = tt.datasets.BayesianNetworkDataset("toy", "C", toy_network, download=True, n_samples=300,
                                       encoder=tt.data.BitPlaneEncoder(2))
    assert d.x.shape == (len(d), 3 * 2) and d.feature_names[:2] == ["A#0", "A#1"]
    assert torch.equal(d.x, tt.data.BitPlaneEncoder(2)(d.data))


def test_text_encoder_gets_padded_word_indices(fake_keras):
    root, _, _ = fake_keras
    hv = tt.data.HypervectorEncoder(8, dim=64, n_bits=4)
    d = tt.datasets.IMDB(root, download=True, num_words=8, encoder=hv)
    padded = torch.full((len(d), max(len(d.sequence(i)) for i in range(len(d)))), -1)
    for i in range(len(d)):
        padded[i, : len(d.sequence(i))] = d.sequence(i)
    assert d.x.shape == (20, 64) and d.n_features == 64 and torch.equal(d.x, hv(padded))
    r = tt.datasets.Reuters(root, train=False, download=True, top_classes=2, num_words=8, encoder=hv)
    assert r.x.shape[1] == 64
    with pytest.raises(TypeError, match="Boolean"):
        tt.datasets.IMDB(root, num_words=8, encoder=lambda t: t.float() * 3)


def test_image_encoder_is_fitted_on_the_training_images(monkeypatch, tmp_path):
    tvd = _torchvision_datasets()

    class FakeMNIST:
        def __init__(self, root, train, download):
            n = 50 if train else 20
            g = torch.Generator().manual_seed(int(train))
            self.data = torch.randint(0, 256, (n, 4, 4), dtype=torch.uint8, generator=g)
            self.targets = torch.arange(n) % 5
            self.classes = [str(c) for c in range(5)]

    monkeypatch.setattr(tvd, "MNIST", FakeMNIST)
    enc = tt.data.ThermometerEncoder(2, flatten=True)  # quantile thresholds: needs a fit
    te = tt.datasets.BooleanImageDataset("mnist", tmp_path, train=False, encoder=enc)
    train_images = FakeMNIST(None, True, False).data.unsqueeze(1).float() / 255
    ref = tt.data.ThermometerEncoder(2, flatten=True).fit(train_images)
    assert torch.equal(te.encoder.thresholds, ref.thresholds)
    assert torch.equal(te.x, ref(te.data.unsqueeze(1).float() / 255)) and te.x.shape == (20, 32)
    agt = tt.datasets.BooleanImageDataset("mnist", tmp_path, encoder=tt.data.AdaptiveThresholdEncoder(3, 0.0))
    assert agt.x.shape == (50, 1, 4, 4) and agt.x.dtype == torch.bool
