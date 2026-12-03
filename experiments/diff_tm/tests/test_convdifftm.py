"""Checks of the convolutional straight-through prototype (phases cv / cv2)."""
import pytest
import torch
from convdifftm import ConvDiffTM
from difftm import DiffTM

import torchtsetlin as tt
from torchtsetlin import functional as F
from torchtsetlin.data import make_2d_noisy_xor

SHAPE, K, N = (2, 9, 8), 3, 6


def _model(device="cpu", **kw):
    kw = dict(dict(patch_size=(4, 3), stride=(1, 2), position_encoding=True, seed=0), **kw)
    m = ConvDiffTM(SHAPE, K, N, **kw).to(device)
    with torch.no_grad():                               # a mix of included and excluded literals, mostly short clauses
        m.w.copy_(torch.randn(m.w.shape, generator=torch.Generator().manual_seed(1)) * 0.8 - 1.6)
        m.w[0] = -3.0                                   # one empty clause
    return m


def _x(device, n=64, p=0.5):
    return torch.rand(n, *SHAPE, device=device) < p


@pytest.mark.parametrize("pos", [True, False])
def test_literals_are_the_library_encoding(device, pos):
    m = _model(device, position_encoding=pos)
    lib = m.to_tsetlin()
    x = _x(device)
    assert lib.n_features == m.n_features
    assert torch.equal(m.literals(x) > 0.5, lib._encode(lib._coerce_input(x)) > 0.5)


@pytest.mark.parametrize("weights", [False, True])
def test_thresholded_model_equals_the_exported_conv_machine(device, weights):
    m = _model(device, clause_weights=weights)
    if weights:
        with torch.no_grad():
            m.a.copy_(torch.rand(K * N, device=device) * 5)
    x = _x(device, p=0.7)
    lib = m.to_tsetlin()
    assert isinstance(lib, tt.ConvTsetlinMachine) and not lib.training
    assert torch.equal(lib.included_mask(), m.w > 0)
    assert torch.equal(lib.evaluate_clauses(x), m.hard_clause_outputs(x))
    assert torch.equal(lib(x), m.hard_votes(x))
    assert torch.equal(lib.predict(x), m.hard_votes(x).argmax(1))
    assert 0 < float(m.hard_clause_outputs(x).float().mean()) < 1      # the check is not vacuous
    assert torch.equal(m.hard_clause_outputs(x.flatten(1)), m.hard_clause_outputs(x))   # flat rows are accepted


@pytest.mark.parametrize("ob", ["max", "lse"])
def test_forward_is_the_convolutional_boolean_clause(device, ob):
    m = _model(device, or_backward=ob)
    x = _x(device, p=0.7)
    lit = m.literals(x)
    B, P, L = lit.shape
    per_patch = F.clause_outputs(lit.reshape(B * P, L), m.hard_include(), empty_value=False).view(B, P, -1)
    out = m.clause_outputs(lit)
    assert set(out.detach().unique().tolist()) <= {0.0, 1.0}
    assert torch.equal(out > 0.5, per_patch.any(dim=1))
    assert torch.equal(m.hard_clause_outputs(x), per_patch.any(dim=1))
    m.train_empty_value = True                          # the flat model's learning rule: empty clauses output 1
    learning = F.clause_outputs(lit.reshape(B * P, L), m.hard_include(), empty_value=True).view(B, P, -1).any(dim=1)
    assert torch.equal(m.clause_outputs(lit) > 0.5, learning)
    assert torch.equal(m.hard_clause_outputs(x, empty_value=True), learning)


def test_trained_forward_is_the_exported_model(device):
    """With the prediction rule in training there is no threshold gap: model(x) == the library's class sums."""
    m = _model(device)
    x = _x(device, p=0.7)
    assert torch.equal(m(x), m.to_tsetlin()(x))
    m.train()
    assert torch.equal(m(x), m.to_tsetlin()(x))


@pytest.mark.parametrize("sb", ["identity", "sigmoid"])
@pytest.mark.parametrize("ob", ["max", "lse"])
def test_one_patch_model_is_the_flat_ste_model(device, sb, ob):
    """With the window as large as the image there is one patch: forward and gradient equal the flat ste."""
    conv = ConvDiffTM(SHAPE, K, N, patch_size=SHAPE[1:], position_encoding=False, ste_backward=sb, or_backward=ob,
                      train_empty_value=True, seed=0).to(device)           # the flat model's rule
    flat = DiffTM(conv.n_features, K, N, clause="ste", ste_backward=sb, seed=0).to(device)
    assert conv.grid == (1, 1) and torch.equal(conv.w, flat.w)
    x = _x(device)
    y = torch.randint(0, K, (64,), device=device)
    for m, xin in ((conv, x), (flat, x.flatten(1))):
        (m.loss(m(xin), y) + 1e-3 * m.expected_length()).backward()
    assert torch.equal(conv(x), flat(x.flatten(1)))
    assert torch.allclose(conv.w.grad, flat.w.grad, atol=1e-6) and conv.w.grad.abs().sum() > 0


def test_max_gradient_is_shared_by_the_best_patches(device):
    """The OR substitute exp(-min_p viol): its gradient reaches only patches at the minimum, evenly."""
    m = _model(device, or_backward="max", train_empty_value=True)        # the OR substitute alone
    x = _x(device, n=8)
    lit = m.literals(x)
    m.clause_outputs(lit).sum().backward()
    got = m.w.grad.clone()
    w = m.w.detach().clone().requires_grad_(True)
    mask = (w > 0).float() + (torch.nn.functional.hardtanh(w) - torch.nn.functional.hardtanh(w).detach())
    viol = (1 - lit) @ mask.t()
    vmin = viol.detach().amin(dim=1, keepdim=True)
    share = (viol.detach() == vmin).float()
    share = share / share.sum(dim=1, keepdim=True)
    # d exp(-vmin) / d viol_p = -exp(-vmin) * share_p
    (-(torch.exp(-vmin) * share).detach() * viol).sum().backward()
    assert torch.allclose(got, w.grad, atol=1e-5)


def test_lse_gradient_reaches_every_patch(device):
    m = _model(device, or_backward="lse", or_tau=2.0, train_empty_value=True)
    x = _x(device, n=8)
    lit = m.literals(x)
    m.clause_outputs(lit).sum().backward()
    got = m.w.grad.clone()
    w = m.w.detach().clone().requires_grad_(True)
    mask = (w > 0).float() + (torch.nn.functional.hardtanh(w) - torch.nn.functional.hardtanh(w).detach())
    viol = (1 - lit) @ mask.t()
    torch.exp(2.0 * torch.logsumexp(-viol / 2.0, dim=1)).sum().backward()
    assert torch.allclose(got, w.grad, atol=1e-4)


def test_empty_clauses_grow_by_type_i_and_never_shrink_to_empty(device):
    """The one-sided 'not empty' factor: an empty clause asked to fire raises exactly the literals that are
    True in its best patches (all patches tie at viol 0: their mean); asked to stay 0 it gets no gradient."""
    m = _model(device)
    with torch.no_grad():
        m.w.fill_(-0.5)                                  # every clause empty, inside the clipped identity's window
    x = _x(device, n=8)
    lit = m.literals(x)
    (-m.clause_outputs(lit).sum()).backward()           # loss -out: asked to fire
    assert torch.allclose(m.w.grad, -lit.mean(dim=1).sum(dim=0).expand_as(m.w), atol=1e-5)
    m.w.grad = None
    m.clause_outputs(lit).sum().backward()              # loss +out: asked to stay 0
    assert torch.count_nonzero(m.w.grad) == 0
    m = _model(device)                                   # a non-empty clause asked to stop firing is never pushed to empty:
    x = _x(device, p=0.9)                                # the factor passes nothing, so the gradient is the OR/AND substitute's
    lit = m.literals(x)
    m.clause_outputs(lit).sum().backward()
    got = m.w.grad.clone()
    ref = _model(device, train_empty_value=True)
    out = ref.clause_outputs(lit)
    vmin = ((1 - lit) @ (ref.w > 0).float().t()).amin(dim=1)
    factor = 1 - torch.exp(-((ref.w > 0).float().sum(dim=1) - vmin))    # its value, without gradient
    (out * factor).sum().backward()
    assert torch.allclose(got, ref.w.grad, atol=1e-5)


def test_gate_noise_trains_and_eval_is_frozen(device):
    m = _model(device, gate_noise=0.05)
    x = _x(device)
    m.train()
    assert set(m(x).detach().unique().tolist()) <= set(range(-N * K, N * K + 1))
    m.eval()
    assert torch.equal(m(x), m(x))
    with pytest.raises(NotImplementedError):
        m.fire_probability(x)


def test_arguments_are_checked():
    with pytest.raises(ValueError):
        ConvDiffTM(SHAPE, K, N, clause="smooth")
    with pytest.raises(ValueError):
        ConvDiffTM(SHAPE, K, N, or_backward="mean")
    with pytest.raises(ValueError):
        ConvDiffTM((1, 3, 3), K, N, patch_size=4)


def test_learns_2d_noisy_xor_and_keeps_it_after_thresholding(device):
    """The 2D Noisy XOR toy (a 2x2 XOR pattern anywhere in a 4x4 image): translation invariant, so no position bits.
    Only the ``max`` substitute: ``lse`` solved it in 3 of 4 seeds at tau 0.25 and fewer at larger tau (not pinned)."""
    ob = "max"
    torch.manual_seed(0)
    xtr, ytr = make_2d_noisy_xor(4000, size=4, noise=0.1, seed=0)
    xte, yte = make_2d_noisy_xor(1000, size=4, noise=0.0, seed=1)
    xtr, ytr, xte, yte = (t.to(device) for t in (xtr, ytr, xte, yte))
    shape = tuple(xtr.shape[1:]) if xtr.dim() == 4 else (1,) + tuple(xtr.shape[1:])
    m = ConvDiffTM(shape, 2, 20, patch_size=2, position_encoding=False, or_backward=ob, seed=0).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    for _ in range(30):
        perm = torch.randperm(len(ytr), device=device)
        for i in range(0, len(ytr), 100):
            idx = perm[i:i + 100]
            loss = m.loss(m(xtr[idx]), ytr[idx]) + 1e-3 * m.expected_length()
            opt.zero_grad()
            loss.backward()
            opt.step()
    lib = m.to_tsetlin()
    acc = float((lib.predict(xte.reshape(len(xte), *shape)) == yte).float().mean())
    assert acc >= 0.95, acc
