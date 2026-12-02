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
SIGN = {"spatial": +1, "contradiction": -1, "diversity": -1, "boundary": +1}   # +1: a positive field pulls towards include


def pixel_permutation(geom: Tuple[int, int, int], seed: int = 0) -> torch.Tensor:
    """A fixed random permutation of the H * W pixel positions (the shuffled-neighbourhood control)."""
    return torch.randperm(geom[1] * geom[2], generator=torch.Generator().manual_seed(seed))


def spatial_field(n: torch.Tensor, geom: Tuple[int, int, int], perm: Optional[torch.Tensor] = None, norm: str = "row") -> torch.Tensor:
    """``norm="row"``: the share of the pixel's own neighbours that are included (weights ``1 / d_u``).
    ``norm="sym"``: weights ``1 / sqrt(d_u d_v)``, the same away from the border and symmetric on it,
    so that the field is the gradient of one pair energy (review R6)."""
    if norm not in ("row", "sym"):
        raise ValueError("norm must be 'row' or 'sym'")
    ch, H, W = geom
    C = n.shape[0]
    x = n.reshape(C, 2 * ch, H * W)
    if perm is not None:                                             # neighbours in a shuffled image
        x = x[:, :, perm.to(n.device)]
    k = torch.ones(1, 1, 3, 3, device=n.device, dtype=n.dtype)
    k[0, 0, 1, 1] = 0
    den = tF.conv2d(torch.ones(1, 1, H, W, device=n.device, dtype=n.dtype), k, padding=1)
    x = x.reshape(C * 2 * ch, 1, H, W)
    if norm == "sym":
        f = tF.conv2d(x / den.sqrt(), k, padding=1) / den.sqrt()
    else:
        f = tF.conv2d(x, k, padding=1) / den
    f = f.reshape(C, 2 * ch, H * W)
    if perm is not None:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(len(perm), device=perm.device)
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


def boundary_field(n: torch.Tensor, geom, perm: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The spin form of the spatial coupling, a signed field in [-1, 1]: the share of included minus
    the share of excluded neighbours. A literal is pulled towards the majority of its neighbours,
    included or not (boundary smoothing); it equals the spatial field where every neighbour is included."""
    return 2 * spatial_field(n, geom, perm) - 1


def field(kind: str, n: torch.Tensor, geom, n_classes: int, perm: Optional[torch.Tensor] = None, norm: str = "row") -> torch.Tensor:
    if kind == "spatial":
        return spatial_field(n, geom, perm, norm)
    if kind == "boundary":
        return boundary_field(n, geom, perm)
    if kind == "contradiction":
        return contradiction_field(n)
    if kind == "diversity":
        return diversity_field(n, n_classes)
    raise ValueError(f"kind must be one of {KINDS + ('boundary',)}")


def energy(kind: str, n: torch.Tensor, geom, n_classes: int, perm: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Path B. ``n``: the occupancy with a gradient (hard value, straight-through). Returns a scalar
    whose gradient on ``n`` is ``-field / C`` for the attracting field and ``+field / C`` for a
    repelling one: adding ``strength * energy`` to the loss applies the coupling."""
    f = field(kind, n.detach(), geom, n_classes, perm)
    return -SIGN[kind] * (n * f).sum(dim=1).mean()


@torch.no_grad()
def coupling_step(model, kind: str, rate: float, geom, perm: Optional[torch.Tensor] = None,
                  uniform: Optional[torch.Tensor] = None, generator: Optional[torch.Generator] = None) -> None:
    """Path A. One coupling step on the automata of a library model: each automaton moves one
    state with probability ``rate * field`` (towards include for the spatial field, towards exclude
    for the other two), clamped to ``[0, 2N - 1]``. ``uniform``: the random numbers (tests)."""
    st, N = model.ta_state, model.n_states
    n = (st >= N).to(torch.float32)
    f = field(kind, n, geom, model.n_classes, perm)
    u = torch.rand(st.shape, device=st.device, generator=generator) if uniform is None else uniform
    hit = u < rate * f
    allowed = getattr(model, "literal_allowed", None)
    if allowed is not None:                                          # switched-off literals never move
        hit &= allowed.to(torch.bool)
    new = (st.to(torch.int16) + SIGN[kind] * hit.to(torch.int16)).clamp_(0, 2 * N - 1)   # uint8 would wrap
    st.copy_(new.to(st.dtype))
    model._refresh_include()


# ---------------------------------------------------------------------------- several couplings, schedules, order parameter
# A term is a dict: kind, rate (Path A: probability per batch; Path B: weight of the energy), and
# optionally perm (shuffled neighbourhood) and norm ("row" | "sym", spatial only).
def pull(terms, n: torch.Tensor, geom, n_classes: int) -> torch.Tensor:
    """Sum over the terms of ``rate * sign * field``: positive pulls towards include, ``(C, 2F)``."""
    out = torch.zeros_like(n)
    for t in terms:
        if t["rate"]:
            out.add_(field(t["kind"], n, geom, n_classes, t.get("perm"), t.get("norm", "row")), alpha=SIGN[t["kind"]] * t["rate"])
    return out


@torch.no_grad()
def step(model, terms, geom, uniform: Optional[torch.Tensor] = None, generator: Optional[torch.Generator] = None,
         clause_mask: Optional[torch.Tensor] = None) -> None:
    """Path A with any number of terms, all read from one snapshot of the automata: an automaton
    moves one state up with probability ``pull`` and down with probability ``-pull``. With one term
    this is :func:`coupling_step`. ``generator``: the coupling's own random stream (the global one,
    which the data feedback uses, is not advanced). ``clause_mask`` ``(C,)`` bool: only these clauses
    move (the gated coupling). Nothing is drawn or written when every rate is 0."""
    if not any(t["rate"] for t in terms):
        return
    st, N = model.ta_state, model.n_states
    p = pull(terms, (st >= N).to(torch.float32), geom, model.n_classes)
    u = torch.rand(st.shape, device=st.device, generator=generator) if uniform is None else uniform
    up, down = u < p, u < -p
    del p, u
    allowed = getattr(model, "literal_allowed", None)
    if allowed is not None:                                          # switched-off literals never move
        up &= allowed.to(torch.bool)
        down &= allowed.to(torch.bool)
    if clause_mask is not None:
        up &= clause_mask.view(-1, 1)
        down &= clause_mask.view(-1, 1)
    new = (st.to(torch.int16) + up.to(torch.int16) - down.to(torch.int16)).clamp_(0, 2 * N - 1)   # uint8 would wrap
    st.copy_(new.to(st.dtype))
    model._refresh_include()


def energy_terms(terms, n: torch.Tensor, geom, n_classes: int, exact: bool = False) -> torch.Tensor:
    """Path B with any number of terms: ``sum rate * energy``. ``exact``: :func:`exact_energy`."""
    out = n.new_zeros(())
    for t in terms:
        if t["rate"]:
            e = exact_energy(t["kind"], n, geom, n_classes, t.get("perm")) if exact else \
                -SIGN[t["kind"]] * (n * field(t["kind"], n.detach(), geom, n_classes, t.get("perm"), t.get("norm", "row"))).sum(dim=1).mean()
            out = out + t["rate"] * e
    return out


def exact_energy(kind: str, n: torch.Tensor, geom, n_classes: int, perm: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The pair energy itself: every coupled pair once, nothing detached, the spatial weights
    symmetric. Its gradient on ``n`` is ``-sign * field / C`` with ``norm="sym"``, the same as
    :func:`energy` gives with the symmetric field (all three fields are linear and symmetric)."""
    if kind not in KINDS:
        raise ValueError("the exact energy is defined for the three pair couplings")
    return -SIGN[kind] * 0.5 * (n * field(kind, n, geom, n_classes, perm, "sym")).sum(dim=1).mean()


SCHEDULES = ("constant", "decay_short", "decay_long", "delayed", "on_off")


def schedule_factor(name: str, epoch: int, H: float) -> float:
    """The share of the base strength in ``epoch`` (from 1). ``H``: the horizon in epochs.

        constant     1
        decay_short  linear from 1 in epoch 1 to 0 in epoch H / 2, then 0
        decay_long   the same to epoch H
        delayed      0 up to epoch H / 4, then 1
        on_off       1 up to epoch H / 4, then 0
    """
    if name == "constant":
        return 1.0
    if name in ("decay_short", "decay_long"):
        end = max(2.0, H / 2 if name == "decay_short" else H)
        return max(0.0, 1.0 - (epoch - 1) / (end - 1))
    if name == "delayed":
        return 0.0 if epoch <= H / 4 else 1.0
    if name == "on_off":
        return 1.0 if epoch <= H / 4 else 0.0
    raise ValueError(f"schedule must be one of {SCHEDULES}")


@torch.no_grad()
def order_parameter(mask: torch.Tensor) -> dict:
    """What shows a lock-in on an include mask ``(C, 2F)``: the share of included literals and the
    share of clauses that include more than half of their literals."""
    length = mask.sum(dim=1)
    return dict(order_included=float(length.sum()) / mask.numel(), order_clauses_over_half=float((2 * length > mask.shape[1]).float().mean()))


@torch.no_grad()
def state_ends(state: torch.Tensor, n_states: int) -> dict:
    """Path A: the share of automata at the lowest and at the highest state."""
    return dict(frac_state_low=float((state == 0).float().mean()), frac_state_high=float((state == 2 * n_states - 1).float().mean()))


@torch.no_grad()
def saturation(w: torch.Tensor) -> dict:
    """Path B: the share of include weights above 1 and below -1 (outside the clipped identity,
    where the task loss gives no gradient)."""
    return dict(frac_w_above_1=float((w > 1).float().mean()), frac_w_below_m1=float((w < -1).float().mean()))


@torch.no_grad()
def occupancy_maps(mask: torch.Tensor, geom, n_classes: int) -> torch.Tensor:
    """``(K, H, W)``: per class, the share of its positive clauses that include a literal of the pixel."""
    ch, H, W = geom
    C = mask.shape[0]
    per = C // n_classes
    pos = mask.reshape(n_classes, per, 2 * ch, H * W)[:, :(per + 1) // 2]
    return pos.any(dim=2).float().mean(dim=1).reshape(n_classes, H, W)


@torch.no_grad()
def shared_literals(mask: torch.Tensor, n_classes: int, top: int = 20):
    """Per class, the ``top`` literals that most positive clauses of the class include:
    ``(ids (K, top), shares (K, top))``."""
    C, L = mask.shape
    per = C // n_classes
    share = mask.reshape(n_classes, per, L)[:, :(per + 1) // 2].float().mean(dim=1)
    v, i = share.topk(min(top, L), dim=1)
    return i, v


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
