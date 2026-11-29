"""Plain per-example port of Tsetlin.jl's ``feedback!`` (commit 0ad6747), with explicit loops.

Test helper only: the slow, obvious version :class:`torchtsetlin.FuzzyTsetlinMachine` is checked
against on fixed random draws (copied from ``experiments/fuzzy_tm/code/reference.py``, where the
experiment's prototype was checked against it and against Tsetlin.jl itself). It follows the
order of the Julia code: for every class, the votes are computed first, then Feedback 1 on one
bank and Feedback 2 on the other; within a clause one literal at a time.

``draws`` holds uniforms in [0, 1): ``clause`` (R,), ``literal`` (R, 2F), ``literal2`` (R, 2F),
``neg`` (). An event with probability p happens when its uniform is < p.
"""
import numpy as np


class RefFuzzyTM:
    def __init__(self, n_features, n_classes, n_clauses, T, s, L=None, LF=1, n_states=256,
                 include_limit=128, type_i="fptm", negatives="all", budget="gate",
                 exclusive_literals=False):
        self.F, self.K, self.Ch = n_features, n_classes, n_clauses // 2
        self.R = self.K * 2 * self.Ch
        self.T, self.s, self.L, self.LF = T, s, L, LF
        self.state_max, self.limit = n_states - 1, include_limit
        self.type_i, self.negatives = type_i, negatives
        self.budget = budget if L is not None else None
        self.exclusive = exclusive_literals
        self.state = np.full((self.R, 2 * self.F), include_limit - 1, dtype=np.int64)
        self.inc = np.zeros((self.R, 2 * self.F), dtype=bool)

    def output(self, r, lit):
        failed = 0
        for i in range(2 * self.F):
            if self.inc[r, i] and not lit[i]:
                failed += 1
        return max(0, self.LF - failed)

    def _refresh(self, r):
        F = self.F
        pos = self.state[r, :F] >= self.limit
        neg = self.state[r, F:] >= self.limit
        if self.exclusive:
            pos = pos & ~self.inc[r, F:]
            neg = neg & ~pos
        self.inc[r, :F], self.inc[r, F:] = pos, neg

    def _forget(self, r, draws):                       # Type Ib
        for i in range(2 * self.F):
            if draws["literal"][r, i] < 1.0 / self.s and self.state[r, i] > 0:
                self.state[r, i] -= 1

    def feedback1(self, r, lit, draws):
        n_inc = int(self.inc[r].sum())
        matching = self.output(r, lit) > 0
        if matching and self.budget == "soft" and n_inc > self.L:
            matching = False                           # tmu: an over-budget clause forgets
        if matching:
            if not (self.budget == "gate" and n_inc >= self.L):
                for i in range(2 * self.F):
                    if lit[i] and self.state[r, i] < self.state_max:
                        self.state[r, i] += 1
            for i in range(2 * self.F):
                if lit[i]:
                    continue
                if self.type_i == "fptm":
                    step = not self.inc[r, i]
                else:
                    step = draws["literal2"][r, i] < 1.0 / self.s
                if step and self.state[r, i] > 0:
                    self.state[r, i] -= 1
        else:
            self._forget(r, draws)
        self._refresh(r)

    def feedback2(self, r, lit):
        if self.output(r, lit) == 0:
            return
        for i in range(2 * self.F):
            if not lit[i] and not self.inc[r, i] and self.state[r, i] < self.state_max:
                self.state[r, i] += 1
        self._refresh(r)

    def votes(self, lit):
        v = []
        for k in range(self.K):
            base = k * 2 * self.Ch
            pos = sum(self.output(r, lit) for r in range(base, base + self.Ch))
            neg = sum(self.output(r, lit) for r in range(base + self.Ch, base + 2 * self.Ch))
            v.append(pos - neg)
        return v

    def update_one(self, x, y, draws):
        x = np.asarray(x, dtype=bool)
        lit = np.concatenate([x, ~x])
        K, Ch, T = self.K, self.Ch, self.T
        drawn = None
        if self.negatives == "one":
            j = min(int(float(np.float32(draws["neg"]) * np.float32(K - 1))), K - 2)
            drawn = j + (1 if j >= y else 0)
        votes = self.votes(lit)
        for k in range(K):
            target = k == y
            if drawn is not None and not target and k != drawn:
                continue
            v = min(max(votes[k], -T), T)
            p = np.float32((T - v) if target else (T + v)) / np.float32(2.0 * T)
            base = k * 2 * Ch
            pos_rows = range(base, base + Ch)
            neg_rows = range(base + Ch, base + 2 * Ch)
            rows1, rows2 = (pos_rows, neg_rows) if target else (neg_rows, pos_rows)
            for r in rows1:
                if draws["clause"][r] < p:
                    self.feedback1(r, lit, draws)
            for r in rows2:
                if draws["clause"][r] < p:
                    self.feedback2(r, lit)

    def predict_one(self, x):
        x = np.asarray(x, dtype=bool)
        return int(np.argmax(self.votes(np.concatenate([x, ~x]))))
