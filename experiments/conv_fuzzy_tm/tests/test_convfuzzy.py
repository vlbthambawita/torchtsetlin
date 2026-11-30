"""Checks of the convolutional fuzzy prototype (GitHub #30, E0)."""
import numpy as np
import pytest
import torch
from convfuzzy import PATCH_RULES, ConvFuzzyTM

import torchtsetlin as tt
from fuzzy_reference import RefFuzzyTM

# Powers of two keep every probability exact in float32 (see the library's tests/test_fuzzy.py).
Z, H, W, K, CLAUSES, T, S, L, LF = 1, 5, 5, 3, 8, 8, 8, 4, 3


def _model(device="cpu", **kw):
    args = dict(n_clauses=CLAUSES, T=T, s=S, patch_size=3, position_encoding=True, input_shape=(Z, H, W),
                max_failed_literals=LF, max_included_literals=L)
    args.update(kw)
    return ConvFuzzyTM(K, **args).to(device)


def test_a_window_over_the_whole_image_is_the_flat_fuzzy_model(device):
    """One patch, no position bits: same automata as FuzzyTsetlinMachine, state for state."""
    x = torch.rand(120, 2, 4, 4, device=device) < 0.5
    y = torch.randint(0, K, (120,), device=device)
    kw = dict(n_clauses=CLAUSES, T=T, s=S, max_failed_literals=LF, max_included_literals=L)
    for sequential in (False, True):
        torch.manual_seed(3)
        conv = ConvFuzzyTM(K, patch_size=4, position_encoding=False, input_shape=(2, 4, 4), **kw).to(device)
        flat = tt.FuzzyTsetlinMachine(32, K, **kw).to(device)
        flat.cuda_graphs = False                      # compare the eager updates of both
        for i in range(0, 120, 12):
            torch.manual_seed(100 + i)
            va = conv.update(x[i:i + 12], y[i:i + 12], sequential=sequential)
            torch.manual_seed(100 + i)
            vb = flat.update(x[i:i + 12].reshape(12, -1), y[i:i + 12], sequential=sequential)
            assert torch.equal(va, vb)
            assert torch.equal(conv.ta_state, flat.ta_state), (sequential, i)
        assert conv.include_count.sum() > 0
        conv.eval(), flat.eval()
        assert torch.equal(conv(x), flat(x.reshape(120, -1)))


def test_tolerance_one_gives_the_ordinary_convolutional_clause(device):
    x = torch.rand(40, Z, H, W, device=device) < 0.5
    fuzzy = _model(device, max_failed_literals=1)
    conv = tt.ConvTsetlinMachine(K, CLAUSES, T, patch_size=3, input_shape=(Z, H, W)).to(device)
    g = torch.Generator().manual_seed(0)
    state = torch.randint(120, 131, tuple(conv.ta_state.shape), generator=g, dtype=torch.uint8).to(device)
    state[0] = 127                                    # one empty clause
    for m in (fuzzy, conv):
        m.ta_state.copy_(state)
        m._refresh_include()
    for mode in (True, False):
        fuzzy.train(mode), conv.train(mode)
        a, b = fuzzy.evaluate_clauses(x) if not mode else fuzzy.clause_outputs(fuzzy._encode(x)), None
        b = conv.evaluate_clauses(x) if not mode else conv.clause_outputs(conv._encode(x))
        assert torch.equal(a > 0, b) and set(a.unique().tolist()) <= {0.0, 1.0}
        assert torch.equal(fuzzy(x), conv(x))


def test_clause_output_is_the_best_patch(device):
    m = _model(device, position_encoding=False, max_failed_literals=4)
    m.ta_state.fill_(m.n_states - 1)
    m.ta_state[0, :9] = m.n_states                    # clause 0: all 9 pixels of the window inked
    m._refresh_include()
    x = torch.zeros(2, 1, 5, 5, dtype=torch.bool, device=device)
    x[0, 0, :3, :3] = True
    x[0, 0, 0, 0] = False                             # best window of image 0 misses one pixel
    x[1, 0, 2, 2] = True                              # image 1: one pixel, eight missing everywhere
    out = m.clause_outputs(m._encode(x), empty_value=False)[:, 0]
    assert out.tolist() == [3.0, 0.0]
    maps = m.patch_clause_outputs(x, empty_value=False)[..., 0]
    assert maps.shape == (2, 3, 3) and float(maps[0, 0, 0]) == 3.0 and float(maps[0].max()) == 3.0


class RefConvFuzzy:
    """Per-example loops: the flat reference port of Tsetlin.jl's feedback, applied to the patch a
    clause is given. Votes use the best patch of every clause."""

    def __init__(self, model, rule):
        self.ref = RefFuzzyTM(model.n_features, K, CLAUSES, T, model.s, L=model.max_included_literals,
                              LF=model.max_failed_literals, n_states=2 * model.n_states, include_limit=model.n_states)
        self.ref.state = model.ta_state.cpu().numpy().astype(np.int64)
        self.ref.inc = self.ref.state >= self.ref.limit
        self.rule = rule

    def outputs(self, lits):
        return np.array([[self.ref.output(r, lit) for r in range(self.ref.R)] for lit in lits])   # (P, R)

    def pick(self, o, u):
        if self.rule == "uniform":
            return int(np.argmax(u * (o > 0)))
        if self.rule == "best":
            return int(np.argmax(o + 0.5 * u))
        with np.errstate(divide="ignore"):
            return int(np.argmax(np.log(o.astype(np.float32)) - np.log(-np.log(np.maximum(u, np.float32(1e-12))))))

    def update(self, lits, y, d):
        ref, Ch = self.ref, self.ref.Ch
        o = self.outputs(lits)
        best = o.max(axis=0)
        votes = [best[k * 2 * Ch:k * 2 * Ch + Ch].sum() - best[k * 2 * Ch + Ch:(k + 1) * 2 * Ch].sum() for k in range(K)]
        for k in range(K):
            v = min(max(votes[k], -T), T)
            p = np.float32((T - v) if k == y else (T + v)) / np.float32(2.0 * T)
            base = k * 2 * Ch
            pos, neg = range(base, base + Ch), range(base + Ch, base + 2 * Ch)
            rows1, rows2 = (pos, neg) if k == y else (neg, pos)
            for r in rows1:
                if d["clause"][r] < p:
                    lit = lits[self.pick(o[:, r], d["patch_i"][r])] if best[r] > 0 else lits[0]
                    ref.feedback1(r, lit, d)
            for r in rows2:
                if d["clause"][r] < p and best[r] > 0:
                    ref.feedback2(r, lits[self.pick(o[:, r], d["patch_ii"][r])])
        return votes


@pytest.mark.parametrize("rule", PATCH_RULES)
def test_single_examples_follow_the_per_example_reference(device, rule):
    model = _model(device, patch_rule=rule)
    ref = RefConvFuzzy(model, rule)
    R, P, L2 = model.n_clauses_total, 9, model.n_literals
    g = torch.Generator().manual_seed(1)
    picked = set()
    for step in range(250):
        x = torch.rand(1, Z, H, W, generator=g) < 0.5
        y = torch.randint(0, K, (1,), generator=g)
        d = dict(clause=torch.rand(R, generator=g), patch_i=torch.rand(R, P, generator=g),
                 patch_ii=torch.rand(R, P, generator=g), literal=torch.rand(R, L2, generator=g))
        model._uniform = lambda *shape, d=d: d["clause"].view(*shape).to(device)
        model._patch_uniform = lambda kind, clauses, P_, d=d: d["patch_" + kind].to(device)[clauses]
        lits = model._encode(x.to(device))[0].cpu().numpy() > 0
        expected = ref.update(lits, int(y), {k: v.numpy() for k, v in d.items()})
        acc = model._new_accumulator(sparse=True)
        votes = model._accumulate_chunk(model._prepare(x.to(device)), y.to(device), acc)
        model._commit(acc, forget_uniform=d["literal"].to(device))
        assert votes.view(-1).tolist() == [float(max(-T, min(T, v))) for v in expected], step
        assert np.array_equal(model.ta_state.cpu().numpy(), ref.ref.state), step
        picked.add(int(model.include_count.max()))
    assert max(picked) >= L and (model.ta_state != model.n_states - 1).any()


@pytest.mark.parametrize("rule", PATCH_RULES)
def test_the_patch_rules_pick_what_they_say(rule):
    m = _model(patch_rule=rule)
    cand = torch.tensor([[0., 1., 3., 0.], [2., 2., 0., 0.]]).repeat(4000, 1)
    idx = m._draw_patch(cand, "i", torch.zeros(8000, dtype=torch.long))
    a, b = idx[0::2], idx[1::2]
    assert not ((a == 0) | (a == 3)).any() and not (b >= 2).any()       # never a patch with output 0
    share = float((a == 2).float().mean())
    expect = {"uniform": 0.5, "best": 1.0, "weighted": 0.75}[rule]
    assert abs(share - expect) < 0.03, share
    assert abs(float((b == 0).float().mean()) - 0.5) < 0.03             # ties are broken at random


def test_clause_weights_follow_the_matching_events(device):
    m = _model(device, clause_weights=True)
    x = torch.rand(64, Z, H, W, device=device) < 0.5
    y = torch.randint(0, K, (64,), device=device)
    for i in range(0, 64, 8):
        m.update(x[i:i + 8], y[i:i + 8])
    assert int(m.weights.min()) >= 1 and int(m.weights.max()) > 1
    m.eval()
    out = m.evaluate_clauses(x)
    w = (m.clause_polarity * m.weights).view(K, CLAUSES)
    assert torch.equal(m(x), (out.float().view(64, K, CLAUSES) * w).sum(2))
    plain = _model(device)
    plain.update(x[:8], y[:8])
    assert int(plain.weights.max()) == 1


@pytest.mark.parametrize("rule", PATCH_RULES)
@pytest.mark.parametrize("position", [False, True])
def test_learns_shapes(device, rule, position):
    from torchtsetlin.data import make_shapes
    x, y = make_shapes(600, size=8, seed=0, device=device)
    xt, yt = make_shapes(400, size=8, seed=1, device=device)
    k = int(y.max()) + 1
    m = ConvFuzzyTM(k, 20, T=16, s=50, patch_size=3, position_encoding=position, max_failed_literals=2,
                    max_included_literals=8, patch_rule=rule).to(device)
    best = 0.0
    for _ in range(25):
        m.train()
        for i in range(0, 600, 20):
            m.update(x[i:i + 20], y[i:i + 20])
        m.eval()
        best = max(best, float((m.predict(xt) == yt).float().mean()))
    assert best > 1.5 / k, best


def test_caches_masks_and_prediction_without_random_numbers(device):
    m = _model(device, literals="positive", init="random")
    start = m.ta_state.clone()
    x = torch.rand(96, Z, H, W, device=device) < 0.5
    y = torch.randint(0, K, (96,), device=device)
    for i in range(0, 96, 12):
        m.update(x[i:i + 12], y[i:i + 12], sequential=i % 24 == 0)
        inc = m.ta_state >= m.n_states
        assert torch.equal(m.include.bool(), inc) and torch.equal(m.include_count, inc.sum(1))
    blocked = m.literal_allowed == 0
    assert torch.equal(m.ta_state[:, blocked], start[:, blocked]) and (m.ta_state != start).any()
    m.eval()
    state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    m(x)
    assert torch.equal(torch.random.get_rng_state(), state)
    if cuda_state is not None:
        assert torch.equal(torch.cuda.get_rng_state(device), cuda_state)


def test_device_side_thermometer_and_augmentation(device):
    import data as D
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (16, 32, 32, 3), generator=g, dtype=torch.uint8)
    ref = D.cifar_reference().encode("therm8", x.numpy())
    assert torch.equal(D.therm_encode(x.to(device)).cpu(), torch.as_tensor(ref))
    xd = x.to(device)
    assert torch.equal(D.augment(xd, pad=0, flip=False), xd)
    a = D.augment(xd)
    assert a.shape == xd.shape and a.dtype == torch.uint8
    one = torch.full((64, 32, 32, 3), 200, dtype=torch.uint8, device=device)
    out = D.augment(one)
    assert set(out.unique().tolist()) <= {0, 200} and (out == 0).any()          # shifts bring in the padding
    # a pure flip mirrors the columns; a pure shift moves every pixel by the same offset
    ramp = torch.arange(32, dtype=torch.uint8, device=device).view(1, 1, 32, 1).expand(200, 32, 32, 3).contiguous()
    f = D.augment(ramp, pad=0, flip=True)[:, 0, :, 0]
    assert ((f == ramp[0, 0, :, 0]) | (f == ramp[0, 0, :, 0].flip(0))).all(dim=1).all()
    assert 0.3 < float((f[:, 0] == 31).float().mean()) < 0.7
