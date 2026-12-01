"""Checks of the differentiable prototype (plan section 4.5, phase D0)."""
import pytest
import torch
from difftm import CLAUSES, DiffTM

import torchtsetlin as tt
from torchtsetlin import functional as F
from torchtsetlin.data import make_noisy_xor

FEAT, K, N = 10, 3, 8


def _model(device="cpu", **kw):
    m = DiffTM(FEAT, K, N, seed=0, **kw).to(device)
    with torch.no_grad():                               # a mix of included and excluded literals
        m.w.copy_(torch.randn(m.w.shape, generator=torch.Generator().manual_seed(1)) * 2 - 1.5)
        m.w[0] = -3.0                                   # one empty clause
    return m


@pytest.mark.parametrize("clause", CLAUSES)
@pytest.mark.parametrize("weights", [False, True])
def test_thresholded_model_equals_the_exported_tsetlin_machine(device, clause, weights):
    m = _model(device, clause=clause, clause_weights=weights)
    assert not m.fuzzy
    if weights:
        with torch.no_grad():
            m.a.copy_(torch.rand(K * N, device=device) * 5)
    x = torch.rand(64, FEAT, device=device) < 0.5
    lib = m.to_tsetlin()
    assert isinstance(lib, tt.TsetlinMachine) and not lib.training
    assert torch.equal(lib.included_mask(), m.w > 0)
    assert torch.equal(lib(x), m.hard_votes(x))
    assert torch.equal(lib.evaluate_clauses(x), m.hard_clause_outputs(x))
    assert torch.equal(lib.predict(x), m.hard_votes(x).argmax(1))
    assert len(lib.rules()) == int((m.clause_length() > 0).sum())


def test_linear_clause_with_tolerance_exports_a_fuzzy_machine(device):
    m = _model(device, clause="linear", max_failed_literals=3)
    x = torch.rand(64, FEAT, device=device) < 0.5
    lib = m.to_tsetlin()
    assert m.fuzzy and isinstance(lib, tt.FuzzyTsetlinMachine) and lib.max_failed_literals == 3
    assert torch.equal(lib(x), m.hard_votes(x))
    assert torch.equal(lib.evaluate_clauses(x).float(), m.hard_clause_outputs(x).float())
    assert float(m.hard_clause_outputs(x).max()) == 3.0 and float(m.hard_clause_outputs(x)[:, 0].max()) == 0.0
    with pytest.raises(NotImplementedError):
        _model(device, clause="linear", max_failed_literals=3, clause_weights=True).to_tsetlin()


@pytest.mark.parametrize("clause", ["ste", "graft"])
def test_hard_forward_is_the_boolean_clause_for_any_weights(device, clause):
    m = _model(device, clause=clause)
    x = torch.rand(40, FEAT, device=device) < 0.5
    lit = m.literals(x)
    expect = F.clause_outputs(lit, m.hard_include(), empty_value=True)        # the learning rule: empty = True
    assert torch.equal(m.clause_outputs(lit) > 0.5, expect)
    assert set(m.clause_outputs(lit).detach().unique().tolist()) <= {0.0, 1.0}


def test_smooth_clause_is_the_product_and_the_boolean_clause_at_the_extremes(device):
    m = _model(device, clause="smooth", temperature=0.7)
    x = torch.rand(30, FEAT, device=device) < 0.5
    lit = m.literals(x)
    p = torch.sigmoid(m.w / 0.7)
    product = (1 - p.unsqueeze(0) * (1 - lit).unsqueeze(1)).prod(dim=2)       # the formula, literal by literal
    assert torch.allclose(m.clause_outputs(lit), product, atol=1e-6)
    with torch.no_grad():
        m.w.copy_(torch.where(m.w > 0, 50.0, -50.0))                          # saturated weights
    assert torch.allclose(m.clause_outputs(lit), F.clause_outputs(lit, m.hard_include(), empty_value=True).float(), atol=1e-6)


def test_linear_clause_is_the_fuzzy_clause_with_hard_inclusion(device):
    m = _model(device, clause="linear", max_failed_literals=3)
    with torch.no_grad():
        m.w.copy_(torch.where(m.w > 0, 50.0, -50.0))
    x = torch.rand(30, FEAT, device=device) < 0.5
    lit = m.literals(x)
    fuzzy = F.fuzzy_clause_outputs(lit, m.hard_include(), 3) / 3
    assert torch.allclose(m.clause_outputs(lit), fuzzy, atol=1e-6)


@pytest.mark.parametrize("clause", ["smooth", "linear"])
def test_gradients_match_finite_differences(clause):
    m = DiffTM(4, 2, 4, clause=clause, max_failed_literals=2, seed=0).double()
    with torch.no_grad():
        m.w.copy_(torch.randn(m.w.shape, dtype=torch.double) * 0.7)
    x = torch.rand(6, 4) < 0.5
    y = torch.randint(0, 2, (6,))

    def f(w):
        neg = 1.0 - m.literals(x)
        if clause == "smooth":
            c = torch.exp(-neg @ torch.nn.functional.softplus(w).t())
        else:
            c = torch.relu(1.0 - (neg @ torch.sigmoid(w).t()) / 2)
        v = (c * m.polarity.double()).view(6, 2, 4).sum(2)
        return torch.nn.functional.cross_entropy(v, y)

    assert torch.allclose(f(m.w), m.loss(m(x), y))
    assert torch.autograd.gradcheck(f, (m.w.detach().clone().requires_grad_(True),), eps=1e-6, atol=1e-5)


@pytest.mark.parametrize("backward", ["identity", "sigmoid"])
@pytest.mark.parametrize("and_backward", ["exp", "linear"])
def test_straight_through_gradient_is_the_substitute(device, backward, and_backward):
    m = _model(device, clause="ste", ste_backward=backward, and_backward=and_backward, max_failed_literals=4)
    x = torch.rand(20, FEAT, device=device) < 0.5
    lit = m.literals(x)
    m.clause_outputs(lit).sum().backward()
    got = m.w.grad.clone()
    # the same sum through the substitutes alone
    w = m.w.detach().clone().requires_grad_(True)
    sub = torch.nn.functional.hardtanh(w) if backward == "identity" else torch.sigmoid(w)
    mask = (w > 0).float() + (sub - sub.detach())
    viol = (1 - lit) @ mask.t()
    (torch.exp(-viol) if and_backward == "exp" else torch.relu(1 - viol / 4)).sum().backward()
    assert torch.allclose(got, w.grad, atol=1e-6) and got.abs().sum() > 0
    if backward == "identity":                          # no gradient through a weight beyond the clip
        assert float(got[(m.w.detach().abs() > 1)].abs().max()) == 0.0


def test_graft_uses_the_smooth_gradient_at_the_hard_value(device):
    m = _model(device, clause="graft")
    s = _model(device, clause="smooth")
    x = torch.rand(20, FEAT, device=device) < 0.5
    coef = torch.randn(20, K * N, device=device)
    (m.clause_outputs(m.literals(x)) * coef).sum().backward()
    (s.clause_outputs(s.literals(x)) * coef).sum().backward()
    assert torch.allclose(m.w.grad, s.w.grad, atol=1e-6)


def test_losses_and_penalty(device):
    m = _model(device, T=4.0)
    v = torch.tensor([[4.0, -4.0, -4.0], [-9.0, 9.0, 0.0]], device=device)
    y = torch.tensor([0, 0], device=device)
    # example 0 is at the margin for every class (0); example 1: (4+4) + (4+4) + (4+0) = 20 of 2T = 8
    assert float(m.loss(v, y, "margin")) == pytest.approx((0 + 20 / 8) / 2)
    assert float(m.loss(v, y, "ce")) == pytest.approx(float(torch.nn.functional.cross_entropy(v, y)))
    assert float(m.expected_length()) == pytest.approx(float(torch.sigmoid(m.w).sum(1).mean()))
    for clause in CLAUSES:                                       # everything starts excluded, whatever the seed
        for seed in range(20):
            assert int(DiffTM(FEAT, K, N, clause=clause, seed=seed).clause_length().sum()) == 0
    start = DiffTM(FEAT, K, N, seed=0)
    ste = DiffTM(784, 10, 20, clause="ste", seed=0)
    assert float(ste.w.abs().max()) <= 1.0                       # inside the window of the clipped identity
    lin = DiffTM(784, 10, 20, clause="linear", max_failed_literals=8, seed=0)        # starts at its kink
    viol = (1 - lin.literals(torch.rand(64, 784) < 0.2)) @ lin.soft_include().t()
    assert 4 < float(viol.mean()) < 16
    soft = DiffTM(784, 10, 20, seed=0)(torch.rand(8, 784) < 0.2)
    assert torch.isfinite(soft).all() and float(DiffTM(784, 10, 20, seed=0).clause_outputs(DiffTM(784, 10, 20, seed=0).literals(torch.rand(8, 784) < 0.2)).min()) > 0.2
    assert float(start(torch.rand(5, FEAT) < 0.5).abs().max()) < 1.0   # empty clauses output about 1: the polarities cancel


@pytest.mark.parametrize("clause", CLAUSES)
def test_learns_noisy_xor_and_keeps_it_after_thresholding(device, clause):
    x, y = make_noisy_xor(3000, n_features=12, noise=0.1, seed=0, device=device)
    xt, yt = make_noisy_xor(2000, n_features=12, noise=0.0, seed=1, device=device)
    torch.manual_seed(0)
    m = DiffTM(12, 2, 20, clause=clause, seed=0).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    for _ in range(40):
        perm = torch.randperm(3000, device=device)
        for i in range(0, 3000, 100):
            idx = perm[i:i + 100]
            loss = m.loss(m(x[idx]), y[idx]) + 1e-3 * m.expected_length()
            opt.zero_grad()
            loss.backward()
            opt.step()
    hard = float((m.to_tsetlin().predict(xt) == yt).float().mean())
    # The thresholded model, evaluated by the library. The grafted clause loses more at the threshold
    # here (0.73 to 0.98 depending on the device's random stream); how reliable it is belongs to D1.
    assert hard > (0.65 if clause == "graft" else 0.9), hard
    assert float(m.clause_length().float().mean()) < 12          # short clauses


def test_arguments_are_checked():
    for bad in (dict(clause="soft"), dict(ste_backward="x"), dict(and_backward="x"), dict(max_failed_literals=0),
                dict(temperature=0)):
        with pytest.raises(ValueError):
            DiffTM(FEAT, K, N, **bad)
    assert "clause='smooth'" in repr(DiffTM(FEAT, K, N))
    assert sum(p.numel() for p in DiffTM(FEAT, K, N, clause_weights=True).parameters()) == K * N * 2 * FEAT + K * N


# ---------------------------------------------------------------------------- stochastic gates
@pytest.mark.parametrize("clause,sb", [("smooth", "identity"), ("ste", "identity"), ("ste", "sigmoid"), ("graft", "identity")])
def test_gate_noise_is_off_in_eval_mode_and_at_zero(device, clause, sb):
    x = torch.rand(32, FEAT, device=device) < 0.5
    ref = _model(device, clause=clause, ste_backward=sb)(x)
    m = _model(device, clause=clause, ste_backward=sb, gate_noise=0.7)
    assert torch.equal(m.eval()(x), ref)                       # frozen model: no noise
    assert not torch.equal(m.train()(x), ref)                  # training mode: sampled gates
    assert torch.equal(_model(device, clause=clause, ste_backward=sb, gate_noise=0.0).train()(x), ref)


def test_sampled_gates_follow_the_inclusion_probability(device):
    m = _model(device, clause="ste", gate_noise=0.5).train()
    torch.manual_seed(0)
    freq = torch.stack([(m.gate_weights() > 0).float() for _ in range(4000)]).mean(0)
    assert (freq - m.include_probability()).abs().max() < 0.05   # P(gate = 1) = sigma(w / g)
    assert torch.equal(m.include_probability(0.0), m.hard_include())


@pytest.mark.parametrize("clause,sb", [("ste", "identity"), ("ste", "sigmoid"), ("graft", "identity")])
def test_noisy_forward_is_boolean_and_reaches_the_weights(device, clause, sb):
    m = _model(device, clause=clause, ste_backward=sb, gate_noise=0.5).train()
    x = torch.rand(64, FEAT, device=device) < 0.5
    out = m.clause_outputs(m.literals(x))
    assert bool(((out == 0) | (out == 1)).all())               # the clause of the sampled gates is exact
    m(x).sum().backward()
    assert m.w.grad is not None and bool(m.w.grad.abs().sum() > 0)


def test_mean_of_the_sampled_clause_is_the_smooth_clause(device):
    """With noise scale = temperature the gates are Bernoulli(soft_include()), and the expected
    Boolean clause is prod (1 - p_i (1 - l_i)): the smooth clause."""
    t = 0.5
    m = _model(device, clause="graft", temperature=t, gate_noise=t).train()
    x = torch.rand(16, FEAT, device=device) < 0.5
    lit = m.literals(x)
    torch.manual_seed(0)
    with torch.no_grad():
        mean = torch.stack([m.clause_outputs(lit) for _ in range(4000)]).mean(0)
        smooth = _model(device, clause="smooth", temperature=t).clause_outputs(lit)
    assert (mean - smooth).abs().max() < 0.05


def test_fire_probability_is_the_frequency_of_the_sampled_boolean_clause(device):
    """Per-firing gate draws: the clause fires with probability prod (1 - p_i (1 - l_i))."""
    m = _model(device, clause="ste", gate_noise=0.5).train()
    x = torch.rand(16, FEAT, device=device) < 0.5
    lit = m.literals(x)
    torch.manual_seed(0)
    freq = torch.stack([m.clause_outputs(lit).detach() for _ in range(4000)]).mean(0)
    q = m.fire_probability(x)
    assert (freq - q).abs().max() < 0.05
    p = m.include_probability()
    assert torch.allclose(q, torch.stack([(1 - p * (1 - row)).prod(dim=1) for row in lit]), atol=1e-5)
