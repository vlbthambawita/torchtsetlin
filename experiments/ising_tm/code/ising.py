"""Ising-coupled Tsetlin machine clauses: fields, the two ways to apply them, clause statistics.

Plan: torchtsetlin_plans/experiments/Ising_TM/PLAN.md. An experiment prototype, not library code.

The coupling variable is the occupancy ``n`` in {0, 1} of a (clause, literal) pair (1 = included),
not a spin in {-1, +1}: only included neighbours exert a force (plan section 4.1). ``n`` has the
shape ``(C, 2F)`` with literals ``[x | NOT x]`` and ``x`` a flattened ``(channels, H, W)`` image.

Fields, each ``(C, 2F)`` in [0, 1]:

    spatial        share of the 8 spatial neighbours (same channel, same half) that are included
    contradiction  1 where the partner literal (x <-> NOT x) of the same clause is included
    diversity      share of the other clauses of the same class and polarity that include the literal

Path B (:func:`energy`): a term for the loss of a ``DiffTM`` whose gradient on the occupancy is the
field: the spatial field attracts, the other two repel.
Path A (:func:`coupling_step`): between two ``update()`` calls of a library ``TsetlinMachine``,
every automaton is moved one state with probability ``rate * field`` (up for spatial, down for
the other two).
"""
from typing import Optional, Tuple

import torch
import torch.nn.functional as tF

KINDS = ("spatial", "contradiction", "diversity")
SIGN = {"spatial": +1, "contradiction": -1, "diversity": -1}         # +1: the field pulls towards include


def pixel_permutation(geom: Tuple[int, int, int], seed: int = 0) -> torch.Tensor:
    """A fixed random permutation of the H * W pixel positions (the shuffled-neighbourhood control)."""
    return torch.randperm(geom[1] * geom[2], generator=torch.Generator().manual_seed(seed))


def spatial_field(n: torch.Tensor, geom: Tuple[int, int, int], perm: Optional[torch.Tensor] = None) -> torch.Tensor:
    ch, H, W = geom
    C = n.shape[0]
    x = n.reshape(C, 2 * ch, H * W)
    if perm is not None:                                             # neighbours in a shuffled image
        x = x[:, :, perm.to(n.device)]
    k = torch.ones(1, 1, 3, 3, device=n.device, dtype=n.dtype)
    k[0, 0, 1, 1] = 0
    num = tF.conv2d(x.reshape(C * 2 * ch, 1, H, W), k, padding=1)
    den = tF.conv2d(torch.ones(1, 1, H, W, device=n.device, dtype=n.dtype), k, padding=1)
    f = (num / den).reshape(C, 2 * ch, H * W)
    if perm is not None:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(len(perm))
        f = f[:, :, inv.to(n.device)]
    return f.reshape(C, -1)


def contradiction_field(n: torch.Tensor) -> torch.Tensor:
    F = n.shape[1] // 2
    return torch.cat([n[:, F:], n[:, :F]], dim=1)


def diversity_field(n: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Clause layout of ``TsetlinMachine``: per class, the first half of the clauses has positive polarity."""
    C, L = n.shape
    per = C // n_classes
    if per % 2:
        raise ValueError("the diversity field needs an even number of clauses per class")
    g = n.reshape(n_classes, 2, per // 2, L)
    return ((g.sum(dim=2, keepdim=True) - g) / max(1, per // 2 - 1)).reshape(C, L)


def field(kind: str, n: torch.Tensor, geom, n_classes: int, perm: Optional[torch.Tensor] = None) -> torch.Tensor:
    if kind == "spatial":
        return spatial_field(n, geom, perm)
    if kind == "contradiction":
        return contradiction_field(n)
    if kind == "diversity":
        return diversity_field(n, n_classes)
    raise ValueError(f"kind must be one of {KINDS}")


def energy(kind: str, n: torch.Tensor, geom, n_classes: int, perm: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Path B. ``n``: the occupancy with a gradient (hard value, straight-through). Returns a scalar
    whose gradient on ``n`` is ``-field / C`` for the attracting field and ``+field / C`` for a
    repelling one: adding ``strength * energy`` to the loss applies the coupling."""
    f = field(kind, n.detach(), geom, n_classes, perm)
    return -SIGN[kind] * (n * f).sum(dim=1).mean()


@torch.no_grad()
def coupling_step(model, kind: str, rate: float, geom, perm: Optional[torch.Tensor] = None,
                  uniform: Optional[torch.Tensor] = None) -> None:
    """Path A. One coupling step on the automata of a library model: each automaton moves one
    state with probability ``rate * field`` (towards include for the spatial field, towards exclude
    for the other two), clamped to ``[0, 2N - 1]``. ``uniform``: the random numbers (tests)."""
    st, N = model.ta_state, model.n_states
    n = (st >= N).to(torch.float32)
    f = field(kind, n, geom, model.n_classes, perm)
    u = torch.rand(st.shape, device=st.device) if uniform is None else uniform
    hit = u < rate * f
    allowed = getattr(model, "literal_allowed", None)
    if allowed is not None:                                          # switched-off literals never move
        hit &= allowed.to(torch.bool)
    new = (st.to(torch.int16) + SIGN[kind] * hit.to(torch.int16)).clamp_(0, 2 * N - 1)   # uint8 would wrap
    st.copy_(new.to(st.dtype))
    model._refresh_include()


@torch.no_grad()
def clause_stats(mask: torch.Tensor, geom, n_classes: int) -> dict:
    """Statistics of an include mask ``(C, 2F)`` (bool)."""
    n = mask.to(torch.float32)
    C, L = n.shape
    F = L // 2
    length = n.sum(dim=1)
    total = float(n.sum().clamp(min=1))
    coh = float((n * (spatial_field(n, geom) > 0)).sum()) / total
    coh_shuf = float((n * (spatial_field(n, geom, pixel_permutation(geom, 12345)) > 0)).sum()) / total
    both = (mask[:, :F] & mask[:, F:]).sum(dim=1)
    per = C // n_classes
    out = dict(mean_clause_len=float(length.mean()), frac_included=float(n.mean()), frac_empty_clauses=float((length == 0).float().mean()),
               coherence=coh, coherence_shuffled=coh_shuf, frac_contradictory_clauses=float((both > 0).float().mean()),
               contradictory_pairs_per_clause=float(both.float().mean()))
    if per % 2 == 0 and per >= 4:
        g = n.reshape(n_classes * 2, per // 2, L)
        inter = g @ g.transpose(1, 2)
        ln = g.sum(dim=2)
        union = ln.unsqueeze(2) + ln.unsqueeze(1) - inter
        off = ~torch.eye(per // 2, dtype=torch.bool, device=n.device).expand_as(inter)
        ok = off & (union > 0)
        jac = torch.where(ok, inter / union.clamp(min=1), torch.zeros_like(inter))
        dup = (ok & (inter == union)).any(dim=2)
        out.update(mean_jaccard=float(jac.sum() / ok.sum().clamp(min=1)), frac_duplicated_clauses=float(dup.float().mean()))
    return out
