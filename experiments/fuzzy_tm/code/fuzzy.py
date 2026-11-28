"""Prototype of the Fuzzy-Pattern Tsetlin machine (FPTM) of Tsetlin.jl, in plain PyTorch.

It follows `src/Tsetlin.jl` at commit 0ad6747 (functions `check_clause`, `vote`, `feedback!`,
`predict`). It is an experiment prototype, not library code: it keeps its own state tensor and
uses nothing from `torchtsetlin`.

Layout
    rows      R = K * 2 * Ch clauses, Ch = n_clauses // 2. Row r belongs to class r // (2 Ch);
              inside a class the first Ch rows are the positive bank, the next Ch the negative.
    literals  2F columns: [x | NOT x].
    state     int16 (R, 2F) in 0 .. n_states - 1; a literal is included when its state is
              >= include_limit. All automata start at include_limit - 1.

One update of a batch computes the feedback events of all its examples from the state at the
start of the batch, sums them and applies them once. With one example per update this is the
algorithm of Tsetlin.jl (one thread): classes, banks and clauses do not depend on each other
within one example, so their order does not matter.

Every difference from the standard machine is a separate option:
    LF                  1 = standard clause (output 0 / 1)
    type_i              "fptm": on a matching clause every true literal +1 and every excluded
                        false literal -1, both with probability 1.
                        "standard": true literals +1 with probability 1, every false literal
                        -1 with probability 1/s.
    negatives           "all": every other class learns from the example. "one": one drawn class.
    budget              "gate": a matching clause with >= L included literals gets no +1 steps.
                        "soft": a matching clause with > L included literals gets Type Ib instead
                        (tmu's rule, torchtsetlin's default). None: no budget.
    include_limit       anywhere in 1 .. n_states - 1
    exclusive_literals  x and NOT x are never both included (rule in DECISIONS.md, D3)
    empty_predict       "vote": an empty clause votes LF when predicting (Tsetlin.jl).
                        "zero": it does not vote (torchtsetlin).
"""
from typing import Dict, Optional

import torch
import torch.nn.functional as tF

Tensor = torch.Tensor


class FuzzyTM:
    def __init__(self, n_features: int, n_classes: int, n_clauses: int, T: int, s: float,
                 L: Optional[int] = None, LF: int = 1, n_states: int = 256,
                 include_limit: int = 128, type_i: str = "fptm", negatives: str = "all",
                 budget: Optional[str] = "gate", exclusive_literals: bool = False,
                 empty_predict: str = "vote", device="cpu", seed: int = 0) -> None:
        assert n_classes >= 2 and n_clauses >= 2 and LF >= 1
        assert 2 <= n_states <= 32768 and 1 <= include_limit <= n_states - 1
        assert type_i in ("fptm", "standard") and negatives in ("all", "one")
        assert budget in ("gate", "soft", None) and empty_predict in ("vote", "zero")
        self.F, self.K, self.Ch = int(n_features), int(n_classes), int(n_clauses) // 2
        self.R = self.K * 2 * self.Ch
        self.T, self.s, self.LF = int(T), float(s), int(LF)
        self.budget = budget if L is not None else None
        self.L = int(L) if L is not None else 0
        self.n_states, self.include_limit = int(n_states), int(include_limit)
        self.type_i, self.negatives = type_i, negatives
        self.exclusive, self.empty_predict = bool(exclusive_literals), empty_predict
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.state = torch.full((self.R, 2 * self.F), self.include_limit - 1, dtype=torch.int16,
                                device=self.device)
        self.inc = torch.zeros((self.R, 2 * self.F), dtype=torch.float32, device=self.device)
        self.count = torch.zeros(self.R, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------ evaluation
    def _literals(self, x: Tensor) -> Tensor:
        x = x.to(self.device).reshape(len(x), -1).bool()
        return torch.cat([x, ~x], dim=1).float()

    def _outputs(self, lit: Tensor) -> Tensor:
        """(B, R) fuzzy clause outputs max(0, LF - failed)."""
        failed = (1.0 - lit) @ self.inc.T
        return (self.LF - failed).clamp_(min=0)

    def _votes(self, out: Tensor) -> Tensor:
        o = out.view(len(out), self.K, 2, self.Ch).sum(dim=3)
        return o[:, :, 0] - o[:, :, 1]

    @torch.no_grad()
    def votes(self, x: Tensor, chunk: int = 2048) -> Tensor:
        res = []
        for i in range(0, len(x), chunk):
            out = self._outputs(self._literals(x[i:i + chunk]))
            if self.empty_predict == "zero":
                out = out * (self.count > 0)
            res.append(self._votes(out))
        return torch.cat(res)

    def predict(self, x: Tensor, chunk: int = 2048) -> Tensor:
        return self.votes(x, chunk).argmax(dim=1)   # first maximum wins, as in Tsetlin.jl

    # ------------------------------------------------------------------ learning
    def _rand(self, *shape) -> Tensor:
        return torch.rand(*shape, device=self.device, generator=self.gen)

    def _thin(self, count: Tensor, rows: Tensor, key: str, draws: Optional[Dict[str, Tensor]],
              single: bool) -> Tensor:
        """Number of successes out of `count` trials with probability 1/s, per element."""
        p = 1.0 / self.s
        if draws is not None:
            return (draws[key][rows] < p).float() * count
        if single:                                    # counts are 0 or 1
            return (self._rand(*count.shape) < p).float() * count
        return torch.binomial(count, torch.full_like(count, p), generator=self.gen)

    @torch.no_grad()
    def update(self, x: Tensor, y: Tensor, draws: Optional[Dict[str, Tensor]] = None) -> Tensor:
        """Learn from a batch; returns the votes before the update, (B, K).

        `draws` (tests only, one example): uniforms `clause` (1, R), `literal` (R, 2F),
        `literal2` (R, 2F) and `neg` (1,) used instead of the generator."""
        lit = self._literals(x)
        y = y.to(self.device).long()
        B, K, Ch, T = len(y), self.K, self.Ch, self.T
        single = B == 1
        assert draws is None or single
        out = self._outputs(lit)
        votes = self._votes(out)
        v = votes.clamp(-T, T)
        is_t = tF.one_hot(y, K).bool()
        p = torch.where(is_t, T - v, T + v) / (2.0 * T)
        if self.negatives == "one":
            u = draws["neg"] if draws is not None else self._rand(B)
            j = (u * (K - 1)).long().clamp_(max=K - 2)
            j = j + (j >= y).long()
            p = p * (is_t | tF.one_hot(j, K).bool())
        u = draws["clause"] if draws is not None else self._rand(B, self.R)
        sel = u.view(B, K, 2, Ch) < p[:, :, None, None]
        bank1 = torch.stack([is_t, ~is_t], dim=2)[..., None]      # the bank that gets Type I
        sel1 = (sel & bank1).view(B, self.R)
        sel2 = (sel & ~bank1).view(B, self.R)
        # rows with an event: Type I always acts, Type II only on a matching clause
        rows = (sel1 | (sel2 & (out > 0))).any(dim=0).nonzero().squeeze(1)
        if rows.numel() == 0:
            return votes
        s1, s2 = sel1[:, rows].float(), sel2[:, rows].float()
        match = (out[:, rows] > 0).float()
        nlit = 1.0 - lit
        excluded = 1.0 - self.inc[rows]

        ia = s1 * match                                # Type I on a matching clause
        if self.budget == "gate":
            plus = ia * (self.count[rows] < self.L).float()
            minus, ib = ia, s1 - ia
        elif self.budget == "soft":
            plus = ia * (self.count[rows] <= self.L).float()
            minus, ib = plus, s1 - plus                # over the budget: Type Ib instead
        else:
            plus, minus, ib = ia, ia, s1 - ia

        delta = plus.T @ lit                           # true literals +1
        false_events = minus.T @ nlit
        if self.type_i == "fptm":
            delta -= false_events * excluded           # excluded false literals -1
        else:
            delta -= self._thin(false_events, rows, "literal2", draws, single)
        n_ib = ib.sum(dim=0)                           # Type Ib: every literal -1 w.p. 1/s
        delta -= self._thin(n_ib[:, None].expand(-1, 2 * self.F).contiguous(), rows, "literal",
                            draws, single)
        delta += ((s2 * match).T @ nlit) * excluded    # Type II: excluded false literals +1

        new = (self.state[rows].to(torch.int32) + delta.to(torch.int32)).clamp_(0, self.n_states - 1)
        self.state[rows] = new.to(torch.int16)
        raw = new >= self.include_limit
        if self.exclusive:
            F = self.F
            old_neg = self.inc[rows, F:] > 0
            pos = raw[:, :F] & ~old_neg
            neg = raw[:, F:] & ~pos
            raw = torch.cat([pos, neg], dim=1)
        inc = raw.float()
        self.inc[rows] = inc
        self.count[rows] = inc.sum(dim=1)
        return votes

    # ------------------------------------------------------------------ statistics
    def literals_per_clause(self) -> float:
        return float(self.count.mean())

    def n_clauses_total(self) -> int:
        return self.R
