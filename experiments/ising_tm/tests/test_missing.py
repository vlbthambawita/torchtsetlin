"""Checks of phase C0 of the CIFAR-10 plan for the missing checks (its section 4)."""
import ising as I
import missing as M
import pytest
import torch
from difftm import DiffTM

import torchtsetlin as tt

GEOM, K, PER = (2, 5, 4), 3, 6          # 2 channels, 5 x 4 pixels, 3 classes, 6 clauses per class
F = GEOM[0] * GEOM[1] * GEOM[2]
C = K * PER
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _mask(seed=0, p=0.3):
    return (torch.rand(C, 2 * F, generator=torch.Generator().manual_seed(seed)) < p).float()


def _neighbours(p):
    _, H, W = GEOM
    r, c = divmod(p, W)
    return [(r + dr) * W + (c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc) and 0 <= r + dr < H and 0 <= c + dc < W]


def _machine(dev="cpu", seed=4):
    m = tt.TsetlinMachine(F, K, PER, T=5, s=3.0).to(dev)
    m.update(torch.rand(8, F, device=dev) < 0.5, torch.randint(0, K, (8,), device=dev))      # allocates the automata
    g = torch.Generator().manual_seed(seed)
    m.ta_state.copy_(torch.randint(0, 2 * m.n_states, m.ta_state.shape, generator=g).to(m.ta_state.dtype))
    m._refresh_include()
    return m


# ---------------------------------------------------------------------------- schedules
def test_schedules():
    H = 40
    assert all(I.schedule_factor("constant", e, H) == 1 for e in (1, 20, 500))
    for name, end in (("decay_short", 20), ("decay_long", 40)):
        f = [I.schedule_factor(name, e, H) for e in range(1, 60)]
        assert f[0] == 1 and f[end - 1] == 0 and all(v == 0 for v in f[end:])
        assert all(a > b for a, b in zip(f[:end - 1], f[1:end]))                             # strictly falling until it is off
        assert f[end // 2] == pytest.approx(1 - (end // 2) / (end - 1))                      # linear
    assert [I.schedule_factor("delayed", e, H) for e in (1, 10, 11, 300)] == [0, 0, 1, 1]
    assert [I.schedule_factor("on_off", e, H) for e in (1, 10, 11, 300)] == [1, 1, 0, 0]
    with pytest.raises(ValueError):
        I.schedule_factor("cosine", 1, H)


def test_the_strength_of_an_epoch_follows_the_schedule_of_each_term():
    job = M.mk("anneal", "A", 0, dict(terms=[M.term("spatial", 0.01, "decay_long"), M.term("diversity", 0.1)]), H=11)
    assert [t["rate"] for t in M.strengths(job, 1)] == [0.01, 0.1]
    assert [t["rate"] for t in M.strengths(job, 6)] == [pytest.approx(0.005), 0.1]
    assert [t["rate"] for t in M.strengths(job, 11)] == [0.0, 0.1]


# ---------------------------------------------------------------------------- fields
def test_symmetric_spatial_field():
    ch, H, W = GEOM
    n = _mask(1)
    sym = I.spatial_field(n, GEOM, norm="sym")
    x = n.reshape(C, 2 * ch, H * W)
    want = torch.zeros_like(x)
    for p in range(H * W):
        want[:, :, p] = sum(x[:, :, q] / (len(_neighbours(p)) * len(_neighbours(q))) ** 0.5 for q in _neighbours(p))
    assert torch.allclose(sym, want.reshape(C, -1), atol=1e-6)
    big = (1, 6, 6)                                                   # its middle 2 x 2 pixels have 8 neighbours that all have 8 neighbours
    m = (torch.rand(2, 2 * 36, generator=torch.Generator().manual_seed(0)) < 0.5).float()
    inner = [p for p in range(36) if len([q for q in range(36) if abs(q // 6 - p // 6) <= 1 and abs(q % 6 - p % 6) <= 1]) == 9]
    deep = [p for p in inner if all(q in inner for q in range(36) if abs(q // 6 - p // 6) <= 1 and abs(q % 6 - p % 6) <= 1)]
    a, b = I.spatial_field(m, big).reshape(2, 2, 36), I.spatial_field(m, big, norm="sym").reshape(2, 2, 36)
    assert deep and torch.allclose(a[:, :, deep], b[:, :, deep], atol=1e-6)                  # the same away from the border
    assert not torch.allclose(a, b)
    # symmetric: the field of a unit mass at u read at v equals that of v read at u
    e = torch.eye(H * W).repeat(1, 2 * ch)[:, :2 * F]                 # row p: pixel p included in every channel
    fs = I.spatial_field(e, GEOM, norm="sym").reshape(H * W, 2 * ch, H * W)[:, 0]
    fr = I.spatial_field(e, GEOM).reshape(H * W, 2 * ch, H * W)[:, 0]
    assert torch.allclose(fs, fs.t(), atol=1e-6) and not torch.allclose(fr, fr.t(), atol=1e-6)


def test_boundary_field_is_included_minus_excluded_neighbours():
    ch, H, W = GEOM
    n = _mask(2)
    x = n.reshape(C, 2 * ch, H * W)
    want = torch.zeros_like(x)
    for p in range(H * W):
        nb = torch.stack([x[:, :, q] for q in _neighbours(p)])
        want[:, :, p] = (nb.sum(0) - (1 - nb).sum(0)) / len(nb)
    assert torch.allclose(I.boundary_field(n, GEOM), want.reshape(C, -1), atol=1e-6)
    full = torch.ones(C, 2 * F)
    assert torch.allclose(I.boundary_field(full, GEOM), I.spatial_field(full, GEOM))         # every neighbour included: the occupancy field


@pytest.mark.parametrize("dev", DEVICES)
def test_shuffled_neighbourhood_with_the_permutation_on_the_device(dev):
    n, perm = _mask(5), I.pixel_permutation(GEOM, 0)
    want = I.spatial_field(n, GEOM, perm)
    assert torch.allclose(I.spatial_field(n.to(dev), GEOM, perm.to(dev)).cpu(), want, atol=1e-6)
    assert not torch.allclose(want, I.spatial_field(n, GEOM))


# ---------------------------------------------------------------------------- Path A: the general step
@pytest.mark.parametrize("gated", [False, True])
def test_step_matches_a_per_automaton_reference(gated):
    m = _machine()
    N = m.n_states
    m.ta_state[0] = 2 * N - 1                                         # at the ends: must not wrap
    m.ta_state[1] = 0
    m._refresh_include()
    before = m.ta_state.clone().long()
    n = (before >= N).float()
    terms = [dict(kind="spatial", rate=0.6, norm="sym"), dict(kind="diversity", rate=0.4), dict(kind="contradiction", rate=0.3),
             dict(kind="boundary", rate=0.2)]
    pull = sum(I.SIGN[t["kind"]] * t["rate"] * I.field(t["kind"], n, GEOM, K, None, t.get("norm", "row")) for t in terms)
    assert torch.allclose(I.pull(terms, n, GEOM, K), pull, atol=1e-6)
    u = torch.rand(m.ta_state.shape, generator=torch.Generator().manual_seed(9))
    gate = torch.rand(C, generator=torch.Generator().manual_seed(3)) < 0.5 if gated else None
    want = before.clone()
    for c in range(C):
        for i in range(2 * F):
            if gate is not None and not gate[c]:
                continue
            if u[c, i] < pull[c, i]:
                want[c, i] = min(2 * N - 1, want[c, i] + 1)
            elif u[c, i] < -pull[c, i]:
                want[c, i] = max(0, want[c, i] - 1)
    I.step(m, terms, GEOM, uniform=u, clause_mask=gate)
    assert torch.equal(m.ta_state.long(), want)
    assert int((want > before).sum()) > 0 and int((want < before).sum()) > 0
    assert torch.equal(m.include.bool(), m.ta_state >= N)             # caches follow the automata
    if gated:
        assert torch.equal(m.ta_state[~gate].long(), before[~gate])


@pytest.mark.parametrize("kind", I.KINDS)
def test_step_with_one_term_is_the_coupling_step(kind):
    a, b = _machine(), _machine()
    u = torch.rand(a.ta_state.shape, generator=torch.Generator().manual_seed(1))
    I.coupling_step(a, kind, 0.5, GEOM, uniform=u)
    I.step(b, [dict(kind=kind, rate=0.5)], GEOM, uniform=u)
    assert torch.equal(a.ta_state, b.ta_state)


@pytest.mark.parametrize("dev", DEVICES)
def test_the_coupling_has_its_own_random_stream(dev):
    m = _machine(dev)
    g = torch.Generator(device=dev).manual_seed(5)
    torch.manual_seed(0)
    cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state(dev) if dev == "cuda" else None
    before = m.ta_state.clone()
    I.step(m, [dict(kind="diversity", rate=0.5)], GEOM, generator=g)
    assert not torch.equal(m.ta_state, before)
    assert torch.equal(torch.get_rng_state(), cpu)                    # the stream of the data feedback did not move
    if dev == "cuda":
        assert torch.equal(torch.cuda.get_rng_state(dev), cuda)
    s = g.get_state()                                                 # and the stream can be saved and continued (checkpoints)
    a = torch.rand(4, device=dev, generator=g)
    g.set_state(s)
    assert torch.equal(a, torch.rand(4, device=dev, generator=g))


@pytest.mark.parametrize("dev", DEVICES)
def test_strength_zero_is_the_uncoupled_machine_bit_for_bit(dev):
    x = torch.rand(40, 64, F, generator=torch.Generator().manual_seed(0)) < 0.5
    y = torch.randint(0, K, (40, 64), generator=torch.Generator().manual_seed(1))
    states = []
    for coupled in (False, True, "late"):
        torch.manual_seed(7)
        m = tt.TsetlinMachine(F, K, PER, T=5, s=3.0).to(dev)
        g = torch.Generator(device=dev).manual_seed(5)
        for b in range(40):
            m.update(x[b].to(dev), y[b].to(dev))
            if coupled:                                               # "late": a real coupling, but only after the compared batches
                I.step(m, [dict(kind="diversity", rate=0.0 if coupled is True or b < 39 else 0.5)], GEOM, generator=g)
            if b == 38:
                states.append(m.ta_state.clone())
        if coupled == "late":
            assert not torch.equal(m.ta_state, states[-1])
    assert torch.equal(states[0], states[1]) and torch.equal(states[0], states[2])


# ---------------------------------------------------------------------------- Path B: energies
@pytest.mark.parametrize("kind", I.KINDS)
def test_exact_energy_counts_every_pair_once_and_its_gradient_is_the_symmetric_field(kind):
    ch, H, W = GEOM
    n = _mask(3).requires_grad_()
    e = I.exact_energy(kind, n, GEOM, K)
    x = n.detach().reshape(C, 2 * ch, H * W)
    if kind == "spatial":
        pairs = sum(float((x[:, :, p] * x[:, :, q]).sum()) / (len(_neighbours(p)) * len(_neighbours(q))) ** 0.5
                    for p in range(H * W) for q in _neighbours(p) if p < q)
    elif kind == "contradiction":
        pairs = float((n.detach()[:, :F] * n.detach()[:, F:]).sum())
    else:
        g = n.detach().reshape(K * 2, PER // 2, 2 * F)
        pairs = sum(float((g[:, a] * g[:, b]).sum()) for a in range(PER // 2) for b in range(a + 1, PER // 2)) / (PER // 2 - 1)
    assert float(e.detach()) == pytest.approx(-I.SIGN[kind] * pairs / C, rel=1e-5)
    e.backward()
    assert torch.allclose(n.grad, -I.SIGN[kind] * I.field(kind, n.detach(), GEOM, K, None, "sym") / C, atol=1e-6)


@pytest.mark.parametrize("exact", [False, True])
def test_energy_terms_move_the_weights_along_the_pull(exact):
    m = DiffTM(F, K, PER, clause="ste", seed=0)
    with torch.no_grad():
        m.w.copy_(torch.rand(m.w.shape, generator=torch.Generator().manual_seed(2)) * 1.6 - 0.8)
    terms = [dict(kind="spatial", rate=0.7, norm="sym"), dict(kind="diversity", rate=0.2), dict(kind="contradiction", rate=0.0)]
    I.energy_terms(terms, m._ste_mask(), GEOM, K, exact=exact).backward()
    assert torch.allclose(m.w.grad, -I.pull(terms, m.hard_include(), GEOM, K) / C, atol=1e-6)


# ---------------------------------------------------------------------------- statistics
def test_order_parameter_state_ends_and_saturation():
    mask = torch.zeros(4, 10, dtype=torch.bool)
    mask[0, :6] = True                                                # over half
    mask[1, :5] = True                                                # exactly half: not over
    o = I.order_parameter(mask)
    assert o["order_included"] == pytest.approx(11 / 40) and o["order_clauses_over_half"] == pytest.approx(0.25)
    st = torch.tensor([[0, 0, 5, 199], [199, 100, 99, 1]], dtype=torch.uint8)
    assert I.state_ends(st, 100) == dict(frac_state_low=0.25, frac_state_high=0.25)
    assert I.saturation(torch.tensor([[1.5, 1.0, -0.2, -1.01]])) == dict(frac_w_above_1=0.25, frac_w_below_m1=0.25)


def test_occupancy_maps_and_shared_literals():
    ch, H, W = GEOM
    mask = torch.zeros(C, 2 * F, dtype=torch.bool)
    mask[0, 0] = True                                                 # class 0, positive clause 0: pixel 0, channel 0
    mask[1, F + H * W + 0] = True                                     # class 0, positive clause 1: NOT pixel 0, channel 1
    mask[2, 1] = True                                                 # class 0, positive clause 2: pixel 1
    mask[3, 5] = True                                                 # class 0, a negative clause: not counted
    occ = I.occupancy_maps(mask, GEOM, K)
    assert occ.shape == (K, H, W)
    assert occ[0, 0, 0] == pytest.approx(2 / 3) and occ[0, 0, 1] == pytest.approx(1 / 3) and float(occ[0].sum()) == pytest.approx(1.0)
    assert float(occ[1:].sum()) == 0
    mask[1, 0] = True
    ids, shares = I.shared_literals(mask, K, top=2)
    assert ids[0, 0] == 0 and shares[0, 0] == pytest.approx(2 / 3) and shares[0, 1] == pytest.approx(1 / 3)


def test_evaluate_counts_coverage_and_cofiring():
    Fx, per = 4, 4                                                    # 2 positive clauses per class
    lib = tt.TsetlinMachine(Fx, M.K, per, T=5, s=3.0)
    lib.update(torch.rand(4, Fx) < 0.5, torch.randint(0, M.K, (4,)))
    N = lib.n_states
    lib.ta_state.fill_(N - 1)
    lib.ta_state[0, 0] = N                                            # class 0, positive clause 0: x0
    lib.ta_state[1, 1] = N                                            # class 0, positive clause 1: x1
    lib._refresh_include()
    lib.eval()
    x = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1]], dtype=torch.bool)
    y = torch.tensor([0, 0, 0, 1])
    out = M.evaluate(lib, x, y, sharing=True)
    assert out["frac_uncovered"] == pytest.approx(2 / 4)              # example 2 (class 0) and example 3 (class 1, no clause)
    assert out["firing_clauses_per_example"] == pytest.approx(3 / 4)
    assert out["frac_clauses_firing"] == pytest.approx(2 / (per * M.K))
    assert out["cofiring"] == pytest.approx(0.5)                      # clause 0 fires on {0, 1}, clause 1 on {0}: 1 / 2 (both orders)


# ---------------------------------------------------------------------------- report and jobs
def test_paired_differences():
    p = M.paired([1.0, 2.0, 3.0])
    half = 4.303 * 1.0 / 3 ** 0.5
    assert p["mean"] == pytest.approx(2.0) and p["lo"] == pytest.approx(2 - half) and p["hi"] == pytest.approx(2 + half) and p["all_positive"]
    assert not M.paired([1.0, -0.5, 2.0])["all_positive"]
    assert M.paired([0.7])["n"] == 1


def test_run_names_are_unique_and_tell_the_arm():
    tags = [j["tag"] for j in M.lock()]
    assert len(tags) == len(set(tags)) == 2 * (1 + sum(len(g) for g in M.GRID.values()))
    assert M.mk("x", "A", 0, {})["tag"] == "A_base_s0"
    j = M.mk("x", "B", 2, dict(terms=[M.term("spatial", 0.003, "decay_short", norm="sym"), M.term("diversity", 0.1)], lam=0.001))
    assert j["tag"] == "B_spatial-sym_j0.003_decayshort+diversity_j0.1_lam0.001_s2"
    assert M.mk("x", "A", 0, dict(terms=[M.term("spatial", 0.01, shuffled=True)], gated=True))["tag"] == "A_spatial-shuf_j0.01_gated_s0"
    assert M.mk("x", "B", 0, dict(ste_backward="sigmoid", clip_w=True))["tag"] == "B_base_sigback_clipw_s0"
