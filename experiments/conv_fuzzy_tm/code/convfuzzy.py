"""Prototype of a convolutional Fuzzy-Pattern Tsetlin machine (GitHub #30).

An experiment prototype, not library code. It combines the library's patch machinery
(``_ConvMixin``: windows, position bits, chunking) with the fuzzy rules of
``FuzzyTsetlinMachine`` by subclassing both outside ``src``; nothing in the library is changed.

Rules
    patch output   max(0, LF - failed_p): LF = ``max_failed_literals``, failed_p = included
                   literals of the clause that are False in patch p
    clause output  the maximum of its patch outputs (the fuzzy OR; the ordinary rule at LF = 1).
                   The clause matches the image when that is above 0
    which patch    one patch per feedback event of a matching clause, drawn independently for
                   Type I and Type II, by ``patch_rule``:
                       "uniform"   uniformly among the patches with output > 0 (as ConvTM)
                       "best"      the patch with the largest output, ties at random
                       "weighted"  with probability proportional to the output
    feedback       the flat fuzzy rules on the literals of that patch: Type I moves its True
                   literals +1 and its excluded False literals -1 with probability 1; a clause
                   that matches no patch forgets every literal with probability 1/s; Type II
                   moves the patch's excluded False literals +1; ``max_included_literals`` is
                   a gate on the +1 steps of Type I
    clause_weights optional integer weight per clause (>= 1), +1 per Type I event and -1 per
                   Type II event of a matching clause; the vote is weight x clause output

Evaluation is dense: the (B, P, C) patch outputs are built for every chunk. No fused kernel, no
CUDA graph. The counts go through the library's ``F.apply_fuzzy_feedback`` /
``F.commit_fuzzy_dense`` unchanged.
"""
from typing import Any, Optional, Tuple

import torch
from torch import Tensor

from torchtsetlin import functional as F
from torchtsetlin.models.base import FeedbackAccumulator
from torchtsetlin.models.conv import _ConvMixin
from torchtsetlin.models.fuzzy import FuzzyTsetlinMachine
from torchtsetlin.utils import chunk_indices

PATCH_RULES = ("uniform", "best", "weighted")


class ConvFuzzyTM(_ConvMixin, FuzzyTsetlinMachine):
    cuda_graphs = False                      # the patch draw below reads indices on the host

    def __init__(self, n_classes: int, n_clauses: int, T: float, s: float = 200.0, *, patch_size=10, stride=1,
                 position_encoding: bool = True, input_shape: Optional[Tuple[int, int, int]] = None,
                 patch_rule: str = "uniform", clause_weights: bool = False, **kwargs) -> None:
        if patch_rule not in PATCH_RULES:
            raise ValueError(f"patch_rule must be one of {PATCH_RULES}")
        self.patch_rule = patch_rule
        self._init_conv(patch_size, stride, position_encoding, input_shape)
        n_features = self.conv_features(self.input_shape) if self.input_shape else None
        super().__init__(n_features, n_classes, n_clauses, T, s, **kwargs)
        self.weighted = bool(clause_weights)          # read by TsetlinMachine._signed_weights

    # ------------------------------------------------------------------ evaluation
    def _fused_eval_ok(self, P: int) -> bool:
        return False                                  # the bit-packed kernel only tests "nothing fails"

    def _patch_outputs(self, literals: Tensor, empty_value: bool) -> Tensor:
        B, P, L = literals.shape
        return F.fuzzy_clause_outputs(literals.reshape(B * P, L), self.include, self.max_failed_literals,
                                      self.include_count, empty_value).view(B, P, -1)

    def _evaluate(self, literals: Tensor, empty_value: bool) -> Tuple[Tensor, Any]:
        per_patch = self._patch_outputs(literals, empty_value)            # (B, P, C)
        return per_patch.amax(dim=1), per_patch

    @torch.no_grad()
    def patch_clause_outputs(self, x, empty_value: Optional[bool] = None) -> Tensor:
        """Fuzzy clause outputs per patch, (B, Py, Px, C)."""
        xb = self._prepare(x)
        Py, Px = self._grid(xb.shape[2], xb.shape[3])
        ev = self.training if empty_value is None else empty_value
        return self._patch_outputs(self._encode(xb), ev).view(xb.shape[0], Py, Px, -1)

    # ------------------------------------------------------------------ learning
    def _patch_uniform(self, kind: str, clauses: Tensor, P: int) -> Tensor:
        """Uniforms (events, P) that pick the patch of each event (one place, so that tests can fix them)."""
        return torch.rand(clauses.shape[0], P, device=clauses.device)

    def _draw_patch(self, cand: Tensor, kind: str, clauses: Tensor) -> Tensor:
        """Patch index per event. cand: (events, P) patch outputs of the event's clause, each row
        with at least one value above 0."""
        P = cand.shape[1]
        if P == 1:
            return torch.zeros(cand.shape[0], dtype=torch.long, device=cand.device)   # no draw
        u = self._patch_uniform(kind, clauses, P).to(torch.float32)
        cand = cand.to(torch.float32)
        if self.patch_rule == "uniform":
            return (u * (cand > 0)).argmax(dim=1)
        if self.patch_rule == "best":
            return (cand + 0.5 * u).argmax(dim=1)        # outputs are integers: u only breaks ties
        # "weighted": Gumbel-max, P(p) proportional to the output
        return (cand.log() - (-u.clamp_min(1e-12).log()).log()).argmax(dim=1)

    def _accumulate_literals(self, literals: Tensor, y_t: Tensor, acc: FeedbackAccumulator) -> Tensor:
        B, P, L = literals.shape
        clause_active = self._clause_active
        out, per_patch = self._evaluate(literals, empty_value=True)
        acc.n_examples += B
        if clause_active is not None:
            out = out * clause_active.to(out.dtype).unsqueeze(0)
        votes = self._votes(out)
        match = out > 0
        type_i, type_ii, _ = self._select_feedback(votes, y_t, match)
        if clause_active is not None:
            type_i = type_i & clause_active.unsqueeze(0)
            type_ii = type_ii & clause_active.unsqueeze(0)
        sel_i, sel_ii = type_i & match, type_ii & match
        acc.rows |= (sel_i | sel_ii).any(dim=0)
        acc.n_ib += (type_i & ~match).sum(dim=0)          # no patch features needed
        flat = literals.reshape(B * P, L)
        E = self._event_block(P)
        for sel, kind in ((sel_i, "i"), (sel_ii, "ii")):
            nz = torch.nonzero(sel, as_tuple=True)
            for ev in chunk_indices(nz[0].numel(), E):
                b_idx, j_idx = nz[0][ev], nz[1][ev]
                p_idx = self._draw_patch(per_patch[b_idx, :, j_idx], kind, j_idx)
                rows = flat[b_idx * P + p_idx].to(acc.dtype)             # (events, 2F)
                if kind == "i":
                    acc.n_true.index_add_(0, j_idx, rows)
                    acc.n_false.index_add_(0, j_idx, 1.0 - rows)
                else:
                    acc.n2.index_add_(0, j_idx, 1.0 - rows)
        if self.weighted:
            dw = sel_i.sum(dim=0) - sel_ii.sum(dim=0)
            acc.extra["dw"] = acc.extra["dw"] + dw if "dw" in acc.extra else dw
        return votes

    def _commit(self, acc: FeedbackAccumulator, forget_uniform: Optional[Tensor] = None) -> None:
        if self.weighted and "dw" in acc.extra:
            self.weights.add_(acc.extra["dw"].to(self.weights.dtype)).clamp_(min=1)
        super()._commit(acc, forget_uniform)

    def extra_repr(self) -> str:
        return (f"patch_rule={self.patch_rule!r}, clause_weights={self.weighted}, " + self.conv_extra_repr() + ", "
                + FuzzyTsetlinMachine.extra_repr(self))
