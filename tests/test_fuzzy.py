"""FuzzyTsetlinMachine: the Fuzzy-Pattern Tsetlin machine of Tsetlin.jl (issues #26, #29)."""
import io

import numpy as np
import pytest
import torch

import torchtsetlin as tt
from fuzzy_reference import RefFuzzyTM
from torchtsetlin import functional as F
from torchtsetlin.data import make_noisy_xor

# Powers of two keep every probability exact in float32, so "uniform < p" agrees with the
# float64 reference on every draw.
FEATURES, CLASSES, CLAUSES, T, S, L, LF = 10, 3, 8, 8, 8, 4, 3


def _model(device="cpu", **kw):
    args = dict(n_clauses=CLAUSES, T=T, s=S, max_failed_literals=LF, max_included_literals=L)
    args.update(kw)
    return tt.FuzzyTsetlinMachine(FEATURES, CLASSES, **args).to(device)


def _reference(model, **kw):
    ref = RefFuzzyTM(FEATURES, CLASSES, CLAUSES, T, model.s, L=model.max_included_literals,
                     LF=model.max_failed_literals, n_states=2 * model.n_states,
                     include_limit=model.n_states, **kw)
    ref.state = model.ta_state.cpu().numpy().astype(np.int64)
    ref.inc = ref.state >= ref.limit
    return ref


def _step(model, x, y, clause_u, forget_u):
    """One example through the model's own accumulate and commit, with the given uniforms."""
    model._uniform = lambda *shape: clause_u.view(*shape)
    acc = model._new_accumulator(sparse=True)
    votes = model._accumulate_chunk(x.view(1, -1), y.view(1), acc)
    model._commit(acc, forget_uniform=forget_u)
    return votes


def test_single_examples_follow_the_reference_port_of_tsetlin_jl(device):
    model = _model(device)
    ref = _reference(model)
    g = torch.Generator().manual_seed(1)
    R = model.n_clauses_total
    for step in range(300):
        x = torch.rand(FEATURES, generator=g) < 0.5
        y = torch.randint(0, CLASSES, (), generator=g)
        cu, fu = torch.rand(R, generator=g), torch.rand(R, 2 * FEATURES, generator=g)
        expected = ref.votes(np.concatenate([x.numpy(), ~x.numpy()]))
        votes = _step(model, x.to(device), y.to(device), cu.to(device), fu.to(device))
        assert votes.view(-1).tolist() == [float(max(-T, min(T, v))) for v in expected], step
        ref.update_one(x.numpy(), int(y), dict(clause=cu.numpy(), literal=fu.numpy()))
        assert np.array_equal(model.ta_state.cpu().numpy(), ref.state), step
    # the run exercised inclusion, the gate and fuzzy matches
    assert model.include_count.max() >= L and (model.ta_state != model.n_states - 1).any()


def test_a_batch_is_the_sum_of_its_examples_from_the_same_state(device):
    model = _model(device, s=2.0 ** 40)                 # no Type Ib forgetting in this test
    x0, y0 = torch.rand(200, FEATURES) < 0.5, torch.randint(0, CLASSES, (200,))
    for i in range(0, 200, 10):                         # some inclusions to start from
        model.update(x0[i:i + 10], y0[i:i + 10])
    start = model.ta_state.cpu().numpy().astype(np.int64)
    assert (model.include_count > 0).any() and start.min() > 20 and start.max() < 235
    x, y = torch.rand(8, FEATURES) < 0.5, torch.randint(0, CLASSES, (8,))
    R = model.n_clauses_total
    draws = dict(clause=np.zeros(R), literal=np.ones((R, 2 * FEATURES)))   # select all, forget nothing
    delta = np.zeros_like(start)
    for b in range(8):
        ref = _reference(model)
        ref.update_one(x[b].numpy(), int(y[b]), draws)
        delta += ref.state - start
    model._uniform = lambda *shape: torch.zeros(*shape, device=device)
    model.update(x, y)
    assert np.array_equal(model.ta_state.cpu().numpy().astype(np.int64), start + delta)


def test_one_failed_literal_allowed_is_the_ordinary_clause(device):
    lit = F.to_literals(torch.rand(50, FEATURES, device=device) < 0.5)
    include = (torch.rand(12, 2 * FEATURES, device=device) < 0.15).float()
    include[0] = 0
    count = include.sum(1)
    for empty in (True, False):
        fuzzy = F.fuzzy_clause_outputs(lit, include, 1, count, empty)
        assert torch.equal(fuzzy > 0, F.clause_outputs(lit, include, count, empty))
        assert set(fuzzy.unique().tolist()) <= {0.0, 1.0}


def test_fuzzy_output_counts_the_failed_literals(device):
    include = torch.zeros(2, 8, device=device)
    include[0, :4] = 1                                   # clause 0: x0 x1 x2 x3
    lit = F.to_literals(torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]], device=device).bool())
    out = F.fuzzy_clause_outputs(lit, include, 3, include.sum(1), empty_value=True)
    assert out[:, 0].tolist() == [3.0, 1.0, 0.0]         # 0, 2 and 4 literals fail
    assert out[:, 1].tolist() == [3.0, 3.0, 3.0]         # the empty clause votes while learning
    assert F.fuzzy_clause_outputs(lit, include, 3, include.sum(1), empty_value=False)[:, 1].tolist() == [0.0] * 3


def test_the_gate_stops_inclusion_steps_only(device):
    N = 8
    state = torch.full((2, 6), N - 1, dtype=torch.uint8, device=device)
    state[:, :2] = N                                     # both clauses include literals 0 and 1
    include = (state >= N).float()
    n_true = torch.tensor([[1., 1, 1, 0, 0, 0]] * 2, device=device)
    n_false = 1 - n_true
    zero = torch.zeros(2, 6, device=device)
    count = torch.tensor([2, 2], device=device)
    for limit, plus in ((2, 0), (3, 1)):                 # at the gate / below it
        st = state.clone()
        F.apply_fuzzy_feedback(st, n_true.clone(), n_false.clone(), torch.zeros(2, device=device), zero.clone(),
                               include, n_states=N, s=100.0, max_included_literals=limit, include_count=count)
        assert st[0].tolist() == [N + plus, N + plus, N - 1 + plus, N - 2, N - 2, N - 2]


def test_included_false_literals_are_not_touched_and_type_ii_includes(device):
    N = 8
    state = torch.tensor([[N, N - 1, N + 2, 3]], dtype=torch.uint8, device=device)
    include = (state >= N).float()
    false_event = torch.ones(1, 4, device=device)        # every literal False in one event
    zero, none = torch.zeros(1, 4, device=device), torch.zeros(1, device=device)
    st = state.clone()                                   # Type I: only the excluded ones step down
    F.apply_fuzzy_feedback(st, zero.clone(), false_event.clone(), none, zero.clone(), include, n_states=N, s=100.0)
    assert st[0].tolist() == [N, N - 2, N + 2, 2]
    st = state.clone()                                   # Type II: only the excluded ones step up
    F.apply_fuzzy_feedback(st, zero.clone(), zero.clone(), none, false_event.clone(), include, n_states=N, s=100.0)
    assert st[0].tolist() == [N, N, N + 2, 4]


def test_states_stay_in_range_with_uint8(device):
    model = _model(device, n_states=4, max_included_literals=None)
    assert model.ta_state.dtype == torch.uint8
    x, y = torch.rand(400, FEATURES) < 0.5, torch.randint(0, CLASSES, (400,))
    for i in range(0, 400, 40):
        model.update(x[i:i + 40], y[i:i + 40])
    assert int(model.ta_state.max()) <= 7 and (model.ta_state == 0).any()


@pytest.mark.parametrize("sequential", [False, True])
def test_include_caches_track_the_automata(device, sequential):
    model = _model(device)
    x, y = torch.rand(120, FEATURES) < 0.5, torch.randint(0, CLASSES, (120,))
    for i in range(0, 120, 12):
        model.update(x[i:i + 12], y[i:i + 12], sequential=sequential)
        inc = model.ta_state >= model.n_states
        assert torch.equal(model.include.bool(), inc)
        assert torch.equal(model.include_count, inc.sum(1))
    assert model.include_count.sum() > 0


@pytest.mark.parametrize("literals", ["positive", "negated"])
@pytest.mark.parametrize("sequential", [False, True])
def test_switched_off_literals_get_no_feedback(device, literals, sequential):
    model = _model(device, literals=literals, init="random")
    start = model.ta_state.clone()
    x, y = torch.rand(200, FEATURES) < 0.5, torch.randint(0, CLASSES, (200,))
    for i in range(0, 200, 20):
        model.update(x[i:i + 20], y[i:i + 20], sequential=sequential)
    blocked = model.literal_allowed == 0
    assert torch.equal(model.ta_state[:, blocked], start[:, blocked])
    assert (model.ta_state != start).any()
    assert not model.included_mask()[:, blocked.cpu()].any()


def test_dropped_clauses_neither_vote_nor_learn(device):
    model = _model(device, drop_clause_p=0.5, drop_granularity="epoch")
    model.resample_dropout()
    active = model._clause_active
    assert 0 < int(active.sum()) < model.n_clauses_total
    start = model.ta_state.clone()
    x, y = torch.rand(100, FEATURES) < 0.5, torch.randint(0, CLASSES, (100,))
    for i in range(0, 100, 10):
        model.update(x[i:i + 10], y[i:i + 10])
    assert torch.equal(model.ta_state[~active], start[~active])
    assert (model.ta_state[active] != start[active]).any()


@pytest.mark.parametrize("negative_classes", ["all", "one"])
@pytest.mark.parametrize("sequential", [False, True])
def test_learns_noisy_xor(device, negative_classes, sequential):
    x, y = make_noisy_xor(2000, n_features=12, noise=0.1, seed=0, device=device)
    xt, yt = make_noisy_xor(2000, n_features=12, noise=0.0, seed=1, device=device)
    model = tt.FuzzyTsetlinMachine(12, 2, n_clauses=20, T=16, s=12, max_failed_literals=4,
                                   max_included_literals=8, negative_classes=negative_classes).to(device)
    best = 0.0
    for _ in range(4 if sequential else 30):
        model.train()
        for i in range(0, len(y), 20):
            model.update(x[i:i + 20], y[i:i + 20], sequential=sequential)
        model.eval()
        best = max(best, float((model.predict(xt) == yt).float().mean()))
    assert best > 0.7, best                              # chance is 0.5


def test_every_class_learns_from_one_example(device):
    """negative_classes='all': with every clause selected, each class sees feedback."""
    for mode, expect in (("all", CLASSES), ("one", 2)):
        model = _model(device, negative_classes=mode, max_included_literals=None)
        model._uniform = lambda *shape: torch.zeros(*shape, device=device)
        model.update(torch.ones(1, FEATURES, dtype=torch.bool, device=device), torch.tensor([0], device=device))
        moved = (model.ta_state != model.n_states - 1).any(1).view(CLASSES, CLAUSES).any(1)
        assert int(moved.sum()) == expect


def test_prediction_uses_the_library_rule_for_empty_clauses(device):
    model = _model(device)
    x = torch.rand(5, FEATURES, device=device) < 0.5
    model.eval()
    assert torch.equal(model(x), torch.zeros(5, CLASSES, device=device))    # all clauses empty: no votes
    model.train()
    assert torch.equal(model(x), torch.zeros(5, CLASSES, device=device))    # LF * (4 positive - 4 negative)
    assert float(model.evaluate_clauses(x).max()) == 0.0


def test_save_and_load(device):
    model = _model(device)
    x, y = torch.rand(100, FEATURES, device=device) < 0.5, torch.randint(0, CLASSES, (100,), device=device)
    model.update(x, y)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    other = _model(device)
    other.load_state_dict(torch.load(buf))
    model.eval(), other.eval()
    assert torch.equal(model(x), other(x))
    assert torch.equal(other.include_count, (other.ta_state >= other.n_states).sum(1))


def test_arguments_are_checked():
    for bad in (dict(max_failed_literals=0), dict(max_failed_literals=2000), dict(negative_classes="some"),
                dict(weighted=True), dict(boost_true_positive=False), dict(budget_mode="hard"),
                dict(focused_negative_sampling=True)):
        with pytest.raises(ValueError):
            _model(**bad)
    model = _model(negative_classes="one", focused_negative_sampling=True)
    assert "max_failed_literals=3" in repr(model) and model.clause_info(0)["max_failed_literals"] == 3


def test_the_standard_fast_paths_are_declined():
    model = _model("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.zeros(4, FEATURES, dtype=torch.bool, device=model.device)
    assert not model._events_eligible(4) and not model._fuse_single_examples(4)
    assert not model._graphs_ok(False, x, False) and not model._graphs_ok(True, x, True)
