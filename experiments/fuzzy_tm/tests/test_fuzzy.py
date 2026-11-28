"""The prototype against the per-example reference port, on fixed draws."""

import numpy as np
import pytest
import torch
from fuzzy import FuzzyTM
from reference import RefFuzzyTM

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
F, K, C = 9, 3, 6

OPTIONS = [
    dict(),                                                        # Tsetlin.jl
    dict(LF=1),
    dict(type_i="standard"),
    dict(negatives="one"),
    dict(budget="soft"),
    dict(budget=None),
    dict(include_limit=12),
    dict(exclusive_literals=True),
    dict(LF=1, type_i="standard", negatives="one", budget="soft", include_limit=8),   # standard TM
    dict(type_i="standard", exclusive_literals=True, negatives="one"),
]


def _pair(device, **opt):
    kw = dict(n_features=F, n_classes=K, n_clauses=C, T=6, s=3.0, L=4, LF=3, n_states=16,
              include_limit=8)
    kw.update(opt)
    return FuzzyTM(device=device, **kw), RefFuzzyTM(**kw)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("opt", OPTIONS, ids=[",".join(f"{k}={v}" for k, v in o.items()) or "fptm" for o in OPTIONS])
def test_prototype_equals_reference_on_fixed_draws(device, opt):
    tm, ref = _pair(device, **opt)
    rng = np.random.default_rng(0)
    seen = set()
    for step in range(400):
        x = rng.random(F) < 0.5
        y = int(rng.integers(K))
        d = dict(clause=rng.random(tm.R, dtype=np.float32), literal=rng.random((tm.R, 2 * F), dtype=np.float32),
                 literal2=rng.random((tm.R, 2 * F), dtype=np.float32), neg=np.float32(rng.random()))
        ref.update_one(x, y, d)
        td = {k: torch.as_tensor(v, device=device) for k, v in d.items()}
        td["clause"], td["neg"] = td["clause"][None], td["neg"][None]
        tm.update(torch.as_tensor(x)[None], torch.tensor([y]), draws=td)
        assert np.array_equal(tm.state.cpu().numpy(), ref.state), f"state differs at step {step}"
        assert np.array_equal(tm.inc.cpu().numpy() > 0, ref.inc), f"mask differs at step {step}"
        assert np.array_equal(tm.count.cpu().numpy(), ref.inc.sum(1))
        seen.update(np.unique(ref.state).tolist())
    xs = rng.random((50, F)) < 0.5
    assert tm.predict(torch.as_tensor(xs)).tolist() == [ref.predict_one(x) for x in xs]
    assert len(seen) > 6 and ref.inc.any(), "the test must move the automata and include literals"


def test_exclusive_literals_never_include_both():
    tm, _ = _pair("cpu", exclusive_literals=True, s=1.5)
    g = torch.Generator().manual_seed(0)
    for _ in range(300):
        tm.update(torch.rand(4, F, generator=g) < 0.5, torch.randint(K, (4,), generator=g))
        assert not ((tm.inc[:, :F] > 0) & (tm.inc[:, F:] > 0)).any()


@pytest.mark.parametrize("empty", ["vote", "zero"])
def test_lf1_is_the_standard_clause(empty):
    """With LF = 1 the output is torchtsetlin's clause output on the same include mask."""
    import torchtsetlin.functional as TF
    tm = FuzzyTM(F, K, C, T=6, s=3.0, L=4, LF=1, n_states=16, include_limit=8, empty_predict=empty)
    g = torch.Generator().manual_seed(1)
    for _ in range(200):
        tm.update(torch.rand(1, F, generator=g) < 0.5, torch.randint(K, (1,), generator=g))
    tm.inc[0] = 0; tm.count[0] = 0                                  # one empty clause
    x = torch.rand(64, F, generator=g) < 0.5
    lit = TF.to_literals(x)
    assert torch.equal(tm._outputs(tm._literals(x)), TF.clause_outputs(lit, tm.inc, empty_value=True).float())
    out = TF.clause_outputs(lit, tm.inc, empty_value=empty == "vote").float()
    assert torch.equal(tm.votes(x), tm._votes(out))


def test_batch_of_one_is_the_sequential_update():
    a, _ = _pair("cpu"); b, _ = _pair("cpu")
    g = torch.Generator().manual_seed(2)
    x = torch.rand(40, F, generator=g) < 0.5
    y = torch.randint(K, (40,), generator=g)
    for i in range(40):
        a.update(x[i:i + 1], y[i:i + 1])
        b.update(x[i:i + 1], y[i:i + 1])
    assert torch.equal(a.state, b.state)                            # same seed, same result


@pytest.mark.parametrize("batch", [1, 16])
@pytest.mark.parametrize("opt", [dict(L=4, LF=2, s=50.0), dict(LF=1, L=6, s=4.0)], ids=["fuzzy", "LF=1"])
def test_learns_noisy_xor(batch, opt):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(3000, 8, generator=g) < 0.5
    y = (x[:, 0] ^ x[:, 1]).long()
    noisy = torch.where(torch.rand(3000, generator=g) < 0.1, 1 - y, y)
    tm = FuzzyTM(8, 2, 20, T=10, n_states=128, include_limit=64, seed=0, **opt)
    for _ in range(15):
        for i in range(0, 2000, batch):
            tm.update(x[i:i + batch], noisy[i:i + batch])
    acc = (tm.predict(x[2000:]) == y[2000:]).float().mean().item()
    assert acc > 0.97, acc


def test_states_stay_in_range_in_batch_mode():
    tm, _ = _pair("cpu", s=1.2)
    g = torch.Generator().manual_seed(3)
    for _ in range(50):
        tm.update(torch.rand(64, F, generator=g) < 0.5, torch.randint(K, (64,), generator=g))
        assert int(tm.state.min()) >= 0 and int(tm.state.max()) <= 15
        assert torch.equal(tm.inc > 0, tm.state >= 8)
