"""Fuzzy-Pattern Tsetlin machine classifier (the algorithm of Tsetlin.jl)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .. import functional as F
from .base import FeedbackAccumulator
from .classifier import TsetlinMachine

__all__ = ["FuzzyTsetlinMachine"]


class FuzzyTsetlinMachine(TsetlinMachine):
    """Multi-class Fuzzy-Pattern Tsetlin machine (Hnilov, arXiv:2508.08350; Tsetlin.jl).

    A clause no longer has to match exactly. It votes ``max(0, max_failed_literals - failed)``,
    where ``failed`` counts its included literals that are False for the input, so a clause
    with many literals still votes, with less weight, when a few of them fail. The feedback
    rules are changed to fit:

    * **Type I on a matching clause** (output above 0): every True literal moves one step
      towards inclusion and every *excluded* False literal one step away from it, both with
      probability 1. Included False literals are not touched.
    * **Type I on a clause that does not match**: every literal one step towards exclusion
      with probability ``1/s``. This is the only use of ``s``, so useful values are large
      (200 to 2 000).
    * **Type II on a matching clause**: every excluded False literal one step towards
      inclusion (the standard rule).
    * **``max_included_literals``** is a gate: a matching clause that includes that many
      literals or more gets no steps towards inclusion. Nothing is reverted.
    * Every class learns from every example (``negative_classes="all"``): the target class
      with probability ``(T - v) / 2T`` per clause, each other class with ``(T + v) / 2T``.

    With these rules a few clauses per class reach what the standard machine needs
    thousands for on image data (``experiments/fuzzy_tm/REPORT.md``: 20 clauses per class,
    97.7 % on MNIST). Clause layout, vote sums, prediction and the rule for empty clauses
    (True while learning, False when predicting) are those of
    :class:`~torchtsetlin.models.TsetlinMachine`. Mini-batches work as for the other models:
    all events of a batch are computed from the automata at its start and applied once.

    Args:
        n_features: number of Boolean features (``None`` = infer from the first batch).
        n_classes: number of classes (``>= 2``).
        n_clauses: clauses **per class** (half positive, half negative polarity).
        T: vote margin. The class sum adds fuzzy outputs, so it can reach
            ``n_clauses / 2 * max_failed_literals``.
        s: specificity of the forgetting in clauses that do not match (see above).
        max_failed_literals: ``LF`` of Tsetlin.jl, between 1 and 1 024. ``1`` gives the
            ordinary 0/1 clause output with the feedback rules above.
        negative_classes: ``"all"`` (default, Tsetlin.jl) or ``"one"`` (one drawn class per
            example, as in :class:`~torchtsetlin.models.TsetlinMachine`; less work per
            example with many classes).
        **kwargs (Any): forwarded to :class:`~torchtsetlin.models.TsetlinMachineBase`
            (``n_states``, ``max_included_literals``, ``drop_clause_p``, ``literals``,
            ``feedback_mode``, ...). ``n_states=128`` (the default) is Tsetlin.jl's 256
            states with the include limit at 128. Not available: ``weighted``,
            ``boost_true_positive=False`` and ``budget_mode`` (the budget is always the gate).

    Shape:
        - input ``x``: ``(B, F)`` Boolean (extra trailing dimensions are flattened).
        - output of :meth:`forward`: ``(B, n_classes)`` float vote sums.

    Example:
        >>> model = FuzzyTsetlinMachine(784, 10, n_clauses=20, T=16, s=800,
        ...                             max_failed_literals=75, max_included_literals=150)
        >>> votes = model.update(x, y)
        >>> pred = model.predict(x)
    """

    def __init__(
        self,
        n_features: Optional[int],
        n_classes: int,
        n_clauses: int,
        T: float,
        s: float = 200.0,
        *,
        max_failed_literals: int = 8,
        negative_classes: str = "all",
        **kwargs,
    ) -> None:
        if int(max_failed_literals) != max_failed_literals or not 1 <= max_failed_literals <= 1024:
            raise ValueError("max_failed_literals must be an integer between 1 and 1024")
        if negative_classes not in ("all", "one"):
            raise ValueError("negative_classes must be 'all' or 'one'")
        if kwargs.get("weighted"):
            raise ValueError("FuzzyTsetlinMachine has no clause weights (weighted=True)")
        if not kwargs.get("boost_true_positive", True):
            raise ValueError("FuzzyTsetlinMachine always memorizes True literals with probability 1")
        if "budget_mode" in kwargs:
            raise ValueError("FuzzyTsetlinMachine has one budget rule (the gate); budget_mode does not apply")
        if kwargs.get("focused_negative_sampling") and negative_classes == "all":
            raise ValueError("focused_negative_sampling needs negative_classes='one'")
        self.max_failed_literals = int(max_failed_literals)
        self.negative_classes = negative_classes
        super().__init__(n_features, n_classes, n_clauses, T, s, **kwargs)

    # ------------------------------------------------------------------ evaluation
    def _evaluate(self, literals: Tensor, empty_value: bool) -> Tuple[Tensor, Any]:
        """Fuzzy clause outputs ``(B, C)``, integer-valued floats in ``[0, max_failed_literals]``."""
        out = F.fuzzy_clause_outputs(literals, self.include, self.max_failed_literals,
                                     self.include_count, empty_value)
        return out, None

    def clause_outputs(self, literals: Tensor, empty_value: Optional[bool] = None) -> Tensor:
        """Fuzzy output of every clause on encoded literals -> ``(B, C)`` float, values in
        ``[0, max_failed_literals]`` (a clause matches where the value is above 0)."""
        return super().clause_outputs(literals, empty_value)

    # ------------------------------------------------------------------ update paths
    #: Largest ``C * 2F`` for which CUDA updates take the dense, graph-capturable commit. Above
    #: it a dense pass per update costs more than the row-sparse commit saves in launches.
    dense_commit_max_elements: int = 1 << 25

    def _dense_commit(self) -> bool:
        """Whether updates use :func:`F.commit_fuzzy_dense` (CUDA, model small enough)."""
        return (self.ta_state.device.type == "cuda"
                and self.ta_state.numel() <= self.dense_commit_max_elements)

    # The kernels of the standard rules must never commit for this model.
    def _events_eligible(self, n_examples: int) -> bool:
        return False

    def _fuse_single_examples(self, n_examples: int = 1) -> bool:
        return False

    def _graphs_ok(self, seq: bool, xb: Tensor, fuse: bool) -> bool:
        """CUDA graphs for the dense commit: a whole batched update, or sequential mode in
        blocks of ``_GRAPH_STEPS`` examples. Needs no Triton (the update is plain tensor code)."""
        if not (self.cuda_graphs and os.environ.get("TORCHTSETLIN_CUDA_GRAPHS", "1") != "0"):
            return False
        if (not self._dense_commit() or self.drop_clause_p > 0.0 or self.drop_literal_p > 0.0
                or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
            return False
        B = xb.shape[0]
        return B > 1 if seq else B <= self._chunk_size(xb)

    # ------------------------------------------------------------------ feedback policy
    def _uniform(self, *shape: int) -> Tensor:
        """The uniforms that select clauses for feedback (one place, so that tests can fix them)."""
        return torch.rand(*shape, device=self.ta_state.device)

    def _select_feedback(
        self, votes: Tensor, y: Tensor, clause_out: Tensor
    ) -> Tuple[Tensor, Tensor, Any]:
        B, K, n = votes.shape[0], self.n_classes, self.n_clauses
        is_tgt = torch.zeros(B, K, dtype=torch.bool, device=votes.device).scatter_(1, y.view(B, 1), True)
        v = votes.clamp(-self.T, self.T)
        p_class = torch.where(is_tgt, self.T - v, self.T + v) / (2.0 * self.T)
        if self.negative_classes == "one":
            y_neg = F.sample_negative_classes(
                y, K, votes=votes, focused=self.focused_negative_sampling, T=self.T
            )
            learns = is_tgt.clone().scatter_(1, y_neg.view(B, 1), True)
            p_class = p_class * learns
        selected = self._uniform(B, K, n) < p_class.unsqueeze(2)
        positive = (self.clause_polarity.view(K, n) > 0).unsqueeze(0)
        type_i = selected & (is_tgt.unsqueeze(2) == positive)   # target: positive clauses; others: negative
        type_ii = selected & (is_tgt.unsqueeze(2) != positive)
        return type_i.view(B, -1), type_ii.view(B, -1), None

    def _accumulate_literals(
        self, literals: Tensor, y_t: Tensor, acc: FeedbackAccumulator
    ) -> Tensor:
        """As in the base class, with "the clause matched" read from the fuzzy output."""
        clause_active = self._clause_active
        out, _ = self._evaluate(literals, empty_value=True)
        acc.n_examples += literals.shape[0]
        if clause_active is not None:
            out = out * clause_active.to(out.dtype).unsqueeze(0)
        votes = self._votes(out)
        match = out > 0
        type_i, type_ii, _ = self._select_feedback(votes, y_t, match)
        if clause_active is not None:
            type_i = type_i & clause_active.unsqueeze(0)
            type_ii = type_ii & clause_active.unsqueeze(0)
        cd = self.compute_dtype
        sel_fire_i = (type_i & match).to(cd)
        sel_fire_ii = (type_ii & match).to(cd)
        acc.rows |= ((type_i | type_ii) & match).any(dim=0)
        acc.n_ib += (type_i & ~match).sum(dim=0)
        neg_lit = 1.0 - literals
        idx = None
        if not self._dense_commit():                            # count only in the rows with events
            idx = ((sel_fire_i + sel_fire_ii).sum(dim=0) > 0).nonzero().squeeze(1)
            if idx.numel() * 4 > sel_fire_i.shape[1]:
                idx = None
        if idx is None:
            sel_fire_t = sel_fire_i.transpose(0, 1)             # (C, B)
            acc.n_true.addmm_(sel_fire_t, literals)
            acc.n_false.addmm_(sel_fire_t, neg_lit)
            acc.n2.addmm_(sel_fire_ii.transpose(0, 1), neg_lit)
        elif idx.numel():
            sel_i = sel_fire_i[:, idx].transpose(0, 1)          # (R, B)
            acc.n_true.index_add_(0, idx, sel_i @ literals)
            acc.n_false.index_add_(0, idx, sel_i @ neg_lit)
            acc.n2.index_add_(0, idx, sel_fire_ii[:, idx].transpose(0, 1) @ neg_lit)
        return votes

    def _commit(self, acc: FeedbackAccumulator, forget_uniform: Optional[Tensor] = None) -> None:
        self.__dict__["_bits_fresh"] = False
        if forget_uniform is None and self._dense_commit():
            F.commit_fuzzy_dense(
                self.ta_state, self.include, self.include_count, acc.n_true, acc.n_false, acc.n_ib,
                acc.n2, n_states=self.n_states, s=self.s,
                max_included_literals=self.max_included_literals,
                literal_active=self._literal_active, single=acc.n_examples == 1,
            )
            acc.reset(counts_clear=True)
        else:
            slab, pos = F.apply_fuzzy_feedback(
                self.ta_state, acc.n_true, acc.n_false, acc.n_ib, acc.n2, self.include,
                n_states=self.n_states, s=self.s, max_included_literals=self.max_included_literals,
                include_count=self.include_count, literal_active=self._literal_active,
                forget_uniform=forget_uniform, rows=acc.rows,
            )
            self._refresh_include_at(slab, pos)
            acc.rows.zero_()
            acc.rows[slab] = True                               # reset() clears exactly these rows
            acc.sparse = True
            acc.reset()
        self.__dict__["_acc_dirty"] = False

    # ------------------------------------------------------------------ interpretation
    def clause_info(self, clause: int, feature_names: Optional[Sequence[str]] = None) -> Dict:
        """As :meth:`TsetlinMachine.clause_info`, plus ``max_failed_literals``: the clause
        votes while fewer than that many of its literals are False."""
        info = super().clause_info(clause, feature_names)
        info["max_failed_literals"] = self.max_failed_literals
        return info

    def rules(
        self,
        feature_names: Optional[Sequence[str]] = None,
        class_names: Optional[Sequence[str]] = None,
        skip_empty: bool = True,
        polarity: Optional[int] = None,
        class_index: Optional[int] = None,
    ) -> List[str]:
        """Human readable rules for all (non-empty) clauses. With ``max_failed_literals > 1`` a
        clause is not a strict conjunction, and the rule says so: ``IF fewer than 3 of
        (x1, NOT x4, x7) fail THEN 2`` (the clause votes 3 minus the number that fail)."""
        if self.max_failed_literals == 1:
            return super().rules(feature_names, class_names, skip_empty, polarity, class_index)
        names = list(class_names or self.class_names or [str(k) for k in range(self.n_classes)])
        out = []
        for j in range(self.n_clauses_total):
            if skip_empty and int(self.include_count[j]) == 0:
                continue
            pol, k = int(self.clause_polarity[j]), int(self.clause_class[j])
            if (polarity is not None and pol != polarity) or (class_index is not None and k != class_index):
                continue
            expr = self.clause_expression(j, feature_names, joiner=", ")
            verdict = f"THEN {names[k]}" if pol > 0 else f"THEN NOT {names[k]}"
            out.append(f"IF fewer than {self.max_failed_literals} of ({expr}) fail {verdict}")
        return out

    @torch.no_grad()
    def explain_clause(self, x, clause: int, feature_names: Optional[Sequence[str]] = None) -> Dict:
        """What one clause does for one input: which of its literals hold, which fail, and its vote.

        Args:
            x (Tensor | ndarray): one example, ``(F,)`` or ``(1, F)``.
            clause: clause index in ``[0, n_clauses_total)``.
            feature_names: names used for the literals.

        Returns:
            A dict with ``clause``, ``class``, ``polarity``, ``satisfied`` and ``failed`` (names
            of the included literals that are True / False for ``x``), ``output``
            (``max(0, max_failed_literals - len(failed))``; 0 for an empty clause, as in
            prediction) and ``vote`` (``polarity * output``).
        """
        xb = self._prepare(x).reshape(1, -1)
        lit = F.to_literals(xb)[0] > 0
        names = self.literal_names(feature_names)
        idx = torch.nonzero(self.included_mask()[clause], as_tuple=False).flatten().tolist()
        satisfied = [names[i] for i in idx if bool(lit[i])]
        failed = [names[i] for i in idx if not bool(lit[i])]
        output = max(0, self.max_failed_literals - len(failed)) if idx else 0
        pol = int(self.clause_polarity[clause])
        return {"clause": int(clause), "class": int(self.clause_class[clause]), "polarity": pol,
                "satisfied": satisfied, "failed": failed, "output": output, "vote": pol * output}

    def extra_repr(self) -> str:
        return (f"max_failed_literals={self.max_failed_literals}, "
                f"negative_classes={self.negative_classes!r}, " + super().extra_repr())
