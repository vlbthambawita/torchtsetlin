"""The encoders against plain definitions and against torchtsetlin's encoders."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import booleanize as E  # noqa: E402
import data as D  # noqa: E402
import models as M  # noqa: E402
from jobs import ENCODINGS  # noqa: E402

torch.manual_seed(0)
X = torch.randint(0, 256, (6, 3, 12, 12), dtype=torch.uint8)
X[0] = 7                                                     # a constant image
STATS = dict(mean=torch.tensor([0.5, 0.4, 0.3]), std=torch.tensor([0.2, 0.2, 0.3]), train=X)


@pytest.mark.parametrize("name", ENCODINGS)
def test_shape_and_values(name):
    y = E.build(name, STATS)(X)
    assert y.shape == (6, 3 * E.n_bits(name), 12, 12) and y.dtype == torch.float32
    if name != "raw":
        assert set(y.unique().tolist()) <= {0.0, 1.0}


def test_bit_planes_are_lossless_and_match_the_library():
    from torchtsetlin.data import BitPlaneEncoder
    b = E.bitplanes(X, 8)
    assert torch.equal(b.bool(), BitPlaneEncoder(8)(X))
    w = (2 ** torch.arange(7, -1, -1)).float().view(1, 1, 8, 1, 1)
    assert torch.equal((b.view(6, 3, 8, 12, 12) * w).sum(2), X.float())
    assert torch.equal(E.bitplanes(X, 4), b.view(6, 3, 8, 12, 12)[:, :, :4].flatten(1, 2))


def test_gray_code_is_lossless_and_neighbours_differ_in_one_bit():
    v = torch.arange(256, dtype=torch.uint8).view(1, 1, 16, 16)
    g = E.bitplanes(v, 8, gray=True).view(8, 256).t()
    assert len({tuple(r.tolist()) for r in g}) == 256
    assert ((g[1:] != g[:-1]).sum(1) == 1).all()


def test_thermometer_matches_the_library_and_is_ordered():
    from torchtsetlin.data import ThermometerEncoder
    y = E.build("therm-u4", STATS)(X).view(6, 3, 4, 12, 12)
    assert (y[:, :, 1:] <= y[:, :, :-1]).all()
    enc = ThermometerEncoder(4, strategy="uniform", value_range=(0, 255)).fit(X.flatten(1).float())
    ref = enc(X.flatten(1).float()).view(6, 3, 12, 12, 4).permute(0, 1, 4, 2, 3)
    assert torch.equal(y.bool(), ref.bool())


def test_quantile_thresholds_split_the_non_background_pixels_evenly():
    x = torch.zeros(1, 1, 100, 100, dtype=torch.uint8)
    x[0, 0, :50] = torch.randint(1, 256, (50, 100), dtype=torch.uint8)       # half background
    thr = E.quantile_thresholds(x, 4)[0]
    fg = x[x > 0].float()
    share = torch.stack([(fg >= t).float().mean() for t in thr])
    assert torch.allclose(share, torch.tensor([0.8, 0.6, 0.4, 0.2]), atol=0.02)


def test_one_hot_has_one_bit_per_value():
    y = E.onehot(X, 8).view(6, 3, 8, 12, 12)
    assert (y.sum(2) == 1).all()
    assert torch.equal(y.argmax(2), X.long() // 32)


def test_adaptive_threshold_matches_the_library():
    from torchtsetlin.data import AdaptiveThresholdEncoder
    assert torch.equal(E.agt(X).bool(), AdaptiveThresholdEncoder(11, 2.0)(X.float()))


def test_otsu_matches_a_plain_loop():
    t = E.otsu_thresholds(X)
    for b in range(X.shape[0]):
        for c in range(3):
            v = X[b, c].flatten().numpy().astype(np.float64)
            best, arg = 0.0, 0
            for k in range(255):
                lo, hi = v[v <= k], v[v > k]
                if len(lo) and len(hi):
                    s = len(lo) * len(hi) / len(v) ** 2 * (lo.mean() - hi.mean()) ** 2
                    if s > best * (1 + 1e-9) + 1e-12:
                        best, arg = s, k
            assert int(t[b, c]) == arg, (b, c)


def test_augment_keeps_pixel_values_and_shape():
    g = torch.Generator().manual_seed(0)
    y = D.augment(X, 2, True, g)
    assert y.shape == X.shape and y.dtype == torch.uint8
    assert torch.equal(D.augment(X, 0, False, g), X)
    one = torch.full((4, 1, 8, 8), 9, dtype=torch.uint8)
    assert set(D.augment(one, 2, True, g).unique().tolist()) <= {0, 9}


@pytest.mark.parametrize("name,params", [("resnet18", 11.2e6), ("wrn28-10", 36.5e6)])
def test_models_take_any_number_of_input_channels(name, params):
    m = M.build(name, 24)
    n = sum(p.numel() for p in m.parameters())
    assert abs(n - params) / params < 0.02
    if name == "resnet18":
        assert m(torch.zeros(2, 24, 28, 28)).shape == (2, 10)
