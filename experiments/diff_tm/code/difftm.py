"""Prototype of a differentiable Tsetlin machine (plan: torchtsetlin_plans/experiments/diff_tm/PLAN.md).

An experiment prototype, not library code. Each (clause, literal) pair holds a real weight ``w``
instead of an integer automaton; the literal is *included* when ``w > 0``. The weights are
trained by PyTorch autograd. After training they are thresholded and exported to an ordinary
``torchtsetlin.TsetlinMachine`` (:meth:`DiffTM.to_tsetlin`), which predicts with the library's
own clause code.

Layout (that of ``TsetlinMachine``): ``n_classes * n_clauses`` clauses, the first
``ceil(n_clauses / 2)`` of each class with positive polarity; literals ``[x | NOT x]``.

Clause functions (``clause=``), with ``viol = (1 - literals) @ inclusion`` per (example, clause):

    smooth   c = prod_i (1 - sigma(w_i / t) (1 - l_i)), computed in log space as
             exp(-(1 - l) @ softplus(w / t)): one matrix product
    linear   c = relu(1 - viol_soft / LF), soft inclusion sigma(w / t): the clause of
             FuzzyTsetlinMachine (max(0, LF - failed) / LF) relaxed. LF = ``max_failed_literals``.
             With LF > 1 the thresholded model is a FuzzyTsetlinMachine with that tolerance
    ste      forward: the exact Boolean clause on the hard mask [w > 0]. Backward: a substitute
             for the threshold (``ste_backward``: "identity" = 1 where |w| <= 1, or "sigmoid") and
             a substitute for the AND (``and_backward``: "exp" = exp(-viol), or "linear"),
             because the exact AND has no gradient once two included literals fail
    graft    forward: the exact Boolean clause; backward: the gradient of the smooth clause at
             the soft point (the gradient grafting of RRL, for one layer)

Stochastic gates (``gate_noise = g > 0``, idea note "stochastic memory"): in training mode the
threshold is taken on ``w + g * L`` with ``L`` logistic noise, one draw per (clause, literal) and
forward pass, shared by the batch. The gate is then a Bernoulli variable with inclusion
probability ``sigma(w / g)``; with ``g = temperature`` it is ``Bernoulli(soft_include())``,
whose mean clause is exactly the ``smooth`` clause. Per function:

    smooth   the relaxed gate sigma((w + g L) / t) in place of sigma(w / t): binary concrete
    ste      the hard gate [w + g L > 0] forward; the substitute derivative is taken at the
             noisy weight (``ste_backward="sigmoid"``: straight-through binary concrete)
    graft    the Boolean clause of the sampled gates forward, the smooth (mean) clause backward

In eval mode there is no noise: the model is the frozen one, and so is the thresholded model.

While training, a clause with nothing included outputs 1 (as a Tsetlin machine does while
learning). :meth:`hard_votes` and the exported model use the prediction rule: it does not vote.
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as tF

import torchtsetlin as tt

CLAUSES = ("smooth", "linear", "ste", "graft")


class DiffTM(nn.Module):
    def __init__(self, n_features: int, n_classes: int, n_clauses: int, *, clause: str = "smooth",
                 max_failed_literals: int = 1, temperature: float = 1.0, ste_backward: str = "identity",
                 and_backward: str = "exp", clause_weights: bool = False, init_mean: Optional[float] = None,
                 init_std: Optional[float] = None, T: Optional[float] = None, gate_noise: float = 0.0, seed: Optional[int] = None) -> None:
        super().__init__()
        if clause not in CLAUSES:
            raise ValueError(f"clause must be one of {CLAUSES}")
        if ste_backward not in ("identity", "sigmoid") or and_backward not in ("exp", "linear"):
            raise ValueError("ste_backward: 'identity' or 'sigmoid'; and_backward: 'exp' or 'linear'")
        if n_classes < 2 or n_clauses < 2 or max_failed_literals < 1 or temperature <= 0 or gate_noise < 0:
            raise ValueError("n_classes >= 2, n_clauses >= 2, max_failed_literals >= 1, temperature > 0, gate_noise >= 0")
        if gate_noise and clause == "linear":
            raise ValueError("gate_noise is defined for the smooth, ste and graft clauses")
        self.gate_noise = float(gate_noise)
        self.n_features, self.n_classes, self.n_clauses = int(n_features), int(n_classes), int(n_clauses)
        self.clause, self.LF, self.t = clause, int(max_failed_literals), float(temperature)
        self.ste_backward, self.and_backward = ste_backward, and_backward
        self.T = float(T) if T is not None else float(n_clauses)       # only used by the margin loss and the export
        C = self.n_classes * self.n_clauses
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        # All literals start excluded (w < 0), as init="boundary" of the library. How far below 0
        # depends on what must carry a gradient at the start (DECISIONS D1):
        #  - soft clauses see sum_i sigma(w_i) over the False literals, about half of the 2F of them.
        #    With w = -log(2F) that sum is about 1/2, so a clause starts near exp(-1/2), not at 0;
        #  - the straight-through pass with the clipped identity only lets gradients through
        #    where |w| <= 1, so its weights start inside that window.
        #  - the piecewise-linear clause is a linear function of the literals until its relu
        #    cuts in, and a linear model has no signal on XOR-like targets. It starts at the kink:
        #    inclusion probability LF / F, so that about LF of the F False literals "fail".
        ste_id = clause == "ste" and ste_backward == "identity"
        if init_mean is None:
            if ste_id:
                init_mean = -0.5
            elif clause == "linear":
                p0 = min(0.45, self.LF / self.n_features)
                init_mean = self.t * math.log(p0 / (1 - p0))
            else:
                init_mean = -math.log(2 * self.n_features)
        if init_std is None:
            init_std = 0.15 if ste_id else 0.5
        w0 = init_mean + init_std * torch.randn(C, 2 * self.n_features, generator=g)
        self.w = nn.Parameter(w0.clamp(min=-0.95 if ste_id else None, max=-1e-3))
        within = torch.arange(C) % self.n_clauses
        self.register_buffer("polarity", torch.where(within < (self.n_clauses + 1) // 2, 1.0, -1.0))
        self.clause_weights = bool(clause_weights)
        self.a = nn.Parameter(torch.ones(C)) if clause_weights else None

    # ------------------------------------------------------------------ pieces
    def literals(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(x.shape[0], -1)
        x = x if x.dtype == torch.bool else x != 0
        return torch.cat([x, ~x], dim=1).to(self.w.dtype)

    def soft_include(self) -> torch.Tensor:
        return torch.sigmoid(self.w / self.t)

    def hard_include(self) -> torch.Tensor:
        return (self.w > 0).to(self.w.dtype)

    def gate_weights(self) -> torch.Tensor:
        """The weights the gates are read from: ``w``, plus logistic noise of scale ``gate_noise``
        in training mode (one draw per gate, shared by the batch)."""
        if not (self.training and self.gate_noise > 0):
            return self.w
        noise = torch.rand_like(self.w).clamp_(1e-6, 1 - 1e-6).logit_()      # in place: one temporary of the size of w
        return torch.add(self.w, noise, alpha=self.gate_noise)

    @torch.no_grad()
    def include_probability(self, scale: Optional[float] = None) -> torch.Tensor:
        """P(gate = 1) under noise of the given scale (default ``gate_noise``): ``sigma(w / scale)``."""
        g = self.gate_noise if scale is None else scale
        return torch.sigmoid(self.w / g) if g > 0 else self.hard_include()

    @torch.no_grad()
    def fire_probability(self, x: torch.Tensor, scale: Optional[float] = None) -> torch.Tensor:
        """P(clause fires) per (example, clause) for a machine that draws every gate anew each time a
        clause is evaluated, gate i included with probability ``p_i = sigma(w_i / scale)``:
        ``prod_i (1 - p_i (1 - l_i))``. The gates are independent, so this is exact, the clauses
        fire independently given the input, and a draw of the stochastic machine is a Bernoulli
        draw from this matrix. A clause whose drawn gates are all excluded fires."""
        g = self.gate_noise if scale is None else scale
        return torch.exp(-(1.0 - self.literals(x)) @ tF.softplus(self.w / g).t())

    def _ste_mask(self, wg: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The hard mask in the forward pass, a substitute derivative in the backward pass."""
        wg = self.w if wg is None else wg
        sub = tF.hardtanh(wg) if self.ste_backward == "identity" else torch.sigmoid(wg / self.t)
        return (wg > 0).to(wg.dtype) + (sub - sub.detach())     # the bracket is exactly 0: the value stays 0 / 1

    def clause_outputs(self, lit: torch.Tensor) -> torch.Tensor:
        """Clause outputs (B, C) of the training forward pass, in [0, 1]."""
        neg = 1.0 - lit                                                     # 1 where the literal is False
        wg = self.gate_weights()                                            # w itself without gate noise
        if self.clause == "smooth":
            return torch.exp(-neg @ tF.softplus(wg / self.t).t())
        if self.clause == "linear":
            return torch.relu(1.0 - (neg @ self.soft_include().t()) / self.LF)
        hard = ((neg @ (wg > 0).to(self.w.dtype).t()) == 0).to(self.w.dtype)  # the Boolean clause
        if self.clause == "graft":
            soft = torch.exp(-neg @ tF.softplus(self.w / self.t).t())
        else:                                                               # "ste"
            viol = neg @ self._ste_mask(wg).t()
            soft = torch.exp(-viol) if self.and_backward == "exp" else torch.relu(1.0 - viol / self.LF)
        return hard + (soft - soft.detach())

    def votes_from(self, clause_out: torch.Tensor) -> torch.Tensor:
        s = self.polarity if self.a is None else self.polarity * self.a
        return (clause_out * s).view(clause_out.shape[0], self.n_classes, self.n_clauses).sum(dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Class sums (B, n_classes) of the training forward pass (differentiable)."""
        return self.votes_from(self.clause_outputs(self.literals(x)))

    # ------------------------------------------------------------------ the thresholded model
    @property
    def fuzzy(self) -> bool:
        """Whether the thresholded model is a fuzzy machine: the linear clause with a tolerance above 1."""
        return self.clause == "linear" and self.LF > 1

    @torch.no_grad()
    def hard_clause_outputs(self, x: torch.Tensor, empty_value: bool = False) -> torch.Tensor:
        """Clauses on the thresholded weights, (B, C): Boolean, or for the fuzzy case the integer
        ``max(0, LF - failed)``. An empty clause is ``empty_value``."""
        m = self.hard_include()
        viol = (1.0 - self.literals(x)) @ m.t()
        out = (self.LF - viol).clamp(min=0) if self.fuzzy else viol == 0
        if not empty_value:
            keep = m.sum(dim=1) > 0
            out = out * keep.to(out.dtype) if self.fuzzy else out & keep
        return out

    @torch.no_grad()
    def hard_votes(self, x: torch.Tensor) -> torch.Tensor:
        """Class sums of the thresholded model with the prediction rule (empty clauses do not vote).
        Clause weights are rounded as the export rounds them."""
        out = self.hard_clause_outputs(x).to(torch.float32)
        s = self.polarity if self.a is None else self.polarity * self.export_weights().to(torch.float32)
        return (out * s).view(out.shape[0], self.n_classes, self.n_clauses).sum(dim=2)

    @torch.no_grad()
    def export_weights(self) -> torch.Tensor:
        return torch.ones_like(self.polarity, dtype=torch.int32) if self.a is None else self.a.round().clamp(min=1).to(torch.int32)

    @torch.no_grad()
    def to_tsetlin(self, n_states: int = 128) -> tt.TsetlinMachine:
        """The thresholded model as a library model: an automaton is at ``n_states`` (included)
        where ``w > 0`` and at ``n_states - 1`` elsewhere; clause weights are rounded to integers
        of at least 1. A ``TsetlinMachine``, or a ``FuzzyTsetlinMachine`` with the same tolerance
        for the linear clause with ``max_failed_literals > 1`` (which has no clause weights)."""
        if self.fuzzy:
            if self.clause_weights:
                raise NotImplementedError("FuzzyTsetlinMachine has no clause weights: export is undefined")
            m = tt.FuzzyTsetlinMachine(self.n_features, self.n_classes, self.n_clauses, T=self.T,
                                       max_failed_literals=self.LF, n_states=n_states).to(self.w.device)
        else:
            m = tt.TsetlinMachine(self.n_features, self.n_classes, self.n_clauses, T=self.T,
                                  weighted=self.clause_weights, n_states=n_states).to(self.w.device)
        state = torch.where(self.w > 0, n_states, n_states - 1).to(m.ta_state.dtype)
        m.ta_state.copy_(state)
        m.weights.copy_(self.export_weights())
        m._refresh_include()
        return m.eval()

    # ------------------------------------------------------------------ losses and statistics
    def loss(self, votes: torch.Tensor, y: torch.Tensor, kind: str = "ce", tau: float = 1.0) -> torch.Tensor:
        """``ce``: cross-entropy on ``votes / tau``. ``margin``: the Tsetlin machine's feedback
        probabilities as a loss, (T - v_y) / 2T for the target class plus (T + v_k) / 2T for the
        others, on sums clamped to [-T, T]."""
        if kind == "ce":
            return tF.cross_entropy(votes / tau, y)
        if kind == "margin":
            v = votes.clamp(-self.T, self.T)
            tgt = tF.one_hot(y, self.n_classes).bool()
            return torch.where(tgt, self.T - v, self.T + v).sum(dim=1).mean() / (2 * self.T)
        raise ValueError("kind must be 'ce' or 'margin'")

    def expected_length(self) -> torch.Tensor:
        """Mean expected number of included literals per clause (the sparsity penalty)."""
        return self.soft_include().sum(dim=1).mean()

    @torch.no_grad()
    def clause_length(self) -> torch.Tensor:
        """Included literals per clause after thresholding, (C,)."""
        return (self.w > 0).sum(dim=1)

    def extra_repr(self) -> str:
        return (f"n_features={self.n_features}, n_classes={self.n_classes}, n_clauses_per_class={self.n_clauses}, "
                f"clause={self.clause!r}, max_failed_literals={self.LF}, temperature={self.t}, "
                f"clause_weights={self.clause_weights}")
