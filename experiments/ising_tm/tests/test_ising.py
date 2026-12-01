"""Checks of the coupling fields, the Path A step and the Path B energy (plan section 4)."""
import ising as I
import pytest
import torch
from difftm import DiffTM

import torchtsetlin as tt

GEOM, K, PER = (2, 5, 4), 3, 6          # 2 channels, 5 x 4 pixels, 3 classes, 6 clauses per class
F = GEOM[0] * GEOM[1] * GEOM[2]
C = K * PER


def _mask(seed=0, p=0.3):
    return (torch.rand(C, 2 * F, generator=torch.Generator().manual_seed(seed)) < p).float()


def _naive_spatial(n, perm=None):
    ch, H, W = GEOM
    x = n.reshape(C, 2 * ch, H * W)
    pos = list(range(H * W)) if perm is None else perm.tolist()     # image position p holds original pixel pos[p]
    out = torch.zeros_like(x)
    for p in range(H * W):
        r, c = divmod(p, W)
        nb = [(r + dr) * W + (c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
              if (dr or dc) and 0 <= r + dr < H and 0 <= c + dc < W]
        out[:, :, pos[p]] = torch.stack([x[:, :, pos[q]] for q in nb]).mean(0)
    return out.reshape(C, -1)


def test_spatial_field_is_the_share_of_included_neighbours():
    n = _mask()
    assert torch.allclose(I.spatial_field(n, GEOM), _naive_spatial(n), atol=1e-6)
    perm = I.pixel_permutation(GEOM, 3)
    assert torch.allclose(I.spatial_field(n, GEOM, perm), _naive_spatial(n, perm), atol=1e-6)
    assert not torch.allclose(I.spatial_field(n, GEOM, perm), I.spatial_field(n, GEOM))


def test_contradiction_and_diversity_fields():
    n = _mask(1)
    f = I.contradiction_field(n)
    assert torch.equal(f[:, :F], n[:, F:]) and torch.equal(f[:, F:], n[:, :F])
    d = I.diversity_field(n, K)
    half = PER // 2
    for c in range(C):
        lo = (c // half) * half                                      # the group: same class, same polarity
        others = [j for j in range(lo, lo + half) if j != c]
        assert torch.allclose(d[c], n[others].mean(0), atol=1e-6)


@pytest.mark.parametrize("kind", I.KINDS)
def test_coupling_step_matches_a_per_automaton_reference(kind):
    m = tt.TsetlinMachine(F, K, PER, T=5, s=3.0)
    m.update(torch.rand(8, F) < 0.5, torch.randint(0, K, (8,)))      # allocates the automata
    g = torch.Generator().manual_seed(4)
    N = m.n_states
    m.ta_state.copy_(torch.randint(0, 2 * N, m.ta_state.shape, generator=g).to(m.ta_state.dtype))
    m.ta_state[0] = 2 * N - 1                                        # at the upper end: must not wrap
    m.ta_state[1] = 0
    m._refresh_include()
    before = m.ta_state.clone().long()
    u = torch.rand(m.ta_state.shape, generator=g)
    n = (before >= N).float()
    f = I.field(kind, n, GEOM, K)
    want = before.clone()
    for c in range(C):
        for i in range(2 * F):
            if u[c, i] < 0.5 * f[c, i]:
                want[c, i] = min(2 * N - 1, max(0, want[c, i] + I.SIGN[kind]))
    I.coupling_step(m, kind, 0.5, GEOM, uniform=u)
    assert torch.equal(m.ta_state.long(), want)
    assert int((want != before).sum()) > 0
    assert torch.equal(m.include.bool(), m.ta_state >= N)             # caches follow the automata


@pytest.mark.parametrize("kind", I.KINDS)
def test_energy_gradient_is_the_field(kind):
    m = DiffTM(F, K, PER, clause="ste", seed=0)
    with torch.no_grad():
        m.w.copy_(torch.rand(m.w.shape, generator=torch.Generator().manual_seed(2)) * 1.6 - 0.8)
    n = m._ste_mask()
    I.energy(kind, n, GEOM, K).backward()
    f = I.field(kind, m.hard_include(), GEOM, K)
    assert torch.allclose(m.w.grad, -I.SIGN[kind] * f / C, atol=1e-6)  # descent moves w along SIGN * field


def test_clause_statistics():
    mask = torch.zeros(C, 2 * F, dtype=torch.bool)
    mask[0, [0, 1]] = True                    # two adjacent pixels of channel 0: coherent
    mask[1, [0, F]] = True                    # x_0 and NOT x_0: a contradiction
    mask[2, [0, 1]] = True                    # a duplicate of clause 0 in the same group
    s = I.clause_stats(mask, GEOM, K)
    assert s["frac_contradictory_clauses"] == pytest.approx(1 / C)
    assert s["coherence"] == pytest.approx(4 / 6)
    assert s["frac_duplicated_clauses"] == pytest.approx(2 / C)
    assert s["mean_clause_len"] == pytest.approx(6 / C)
