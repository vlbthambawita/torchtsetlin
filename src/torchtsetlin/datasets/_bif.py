"""Discrete Bayesian networks in BIF format (the bnlearn repository format): a parser and a
vectorised forward sampler."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import torch
from torch import Tensor

__all__ = ["BayesianNetwork", "parse_bif"]

_VAR = re.compile(r"variable\s+(\S+)\s*\{\s*type\s+discrete\s*\[\s*(\d+)\s*\]\s*\{([^}]*)\}\s*;\s*\}", re.S)
_PROB = re.compile(r"probability\s*\(\s*([^)|]+?)\s*(?:\|\s*([^)]*))?\)\s*\{([^}]*)\}", re.S)
_ROW = re.compile(r"\(([^)]*)\)\s*([^;]*);")


def _floats(s: str) -> List[float]:
    return [float(t) for t in s.replace(",", " ").split()]


class BayesianNetwork:
    """A discrete Bayesian network: variables, their states, parents and conditional
    probability tables (CPTs). ``cpts[v]`` has shape ``(prod(parent states), n_states)`` with
    the *first* parent varying slowest (mixed radix over ``parents[v]`` in order)."""

    def __init__(self, states: Dict[str, List[str]], parents: Dict[str, List[str]],
                 cpts: Dict[str, Tensor]) -> None:
        self.states = states
        self.parents = parents
        self.cpts = cpts
        self.variables = list(states)
        self.order = self._topological_order()

    def _topological_order(self) -> List[str]:
        order, seen, temp = [], set(), set()

        def visit(v: str) -> None:
            if v in seen:
                return
            if v in temp:
                raise ValueError(f"the network has a cycle through {v!r}")
            temp.add(v)
            for p in self.parents[v]:
                visit(p)
            temp.discard(v)
            seen.add(v)
            order.append(v)

        for v in self.variables:
            visit(v)
        return order

    def children(self, v: str) -> List[str]:
        return [c for c in self.variables if v in self.parents[c]]

    def markov_blanket(self, v: str) -> List[str]:
        """Parents, children and the children's other parents of ``v`` (network order)."""
        if v not in self.states:
            raise KeyError(f"unknown variable {v!r}")
        kids = self.children(v)
        mb = set(self.parents[v]) | set(kids)
        for c in kids:
            mb |= set(self.parents[c])
        mb.discard(v)
        return [u for u in self.variables if u in mb]

    def sample(self, n: int, generator: Optional[torch.Generator] = None) -> Tensor:
        """``n`` forward samples as state codes ``(n, n_variables)`` (``torch.int16``), columns
        in :attr:`variables` order."""
        col = {v: i for i, v in enumerate(self.variables)}
        out = torch.zeros(n, len(self.variables), dtype=torch.long)
        for v in self.order:
            cfg = torch.zeros(n, dtype=torch.long)
            for p in self.parents[v]:
                cfg = cfg * len(self.states[p]) + out[:, col[p]]
            probs = self.cpts[v][cfg]  # (n, k)
            u = torch.rand(n, 1, generator=generator, dtype=torch.float64)
            cum = probs.cumsum(dim=1)
            cum[:, -1] = float("inf")  # rows that sum to 1 - eps still pick a state
            out[:, col[v]] = (cum <= u).sum(dim=1)
        return out.to(torch.int16)


def parse_bif(text: str) -> BayesianNetwork:
    states: Dict[str, List[str]] = {}
    for name, k, body in _VAR.findall(text):
        sts = [s.strip() for s in body.split(",") if s.strip()]
        if len(sts) != int(k):
            raise ValueError(f"variable {name!r} declares {k} states but lists {len(sts)}")
        states[name] = sts
    if not states:
        raise ValueError("no discrete variables found in BIF text")
    parents: Dict[str, List[str]] = {}
    cpts: Dict[str, Tensor] = {}
    for child, plist, body in _PROB.findall(text):
        child = child.strip()
        pars = [p.strip() for p in plist.split(",") if p.strip()] if plist else []
        if child not in states or any(p not in states for p in pars):
            raise ValueError(f"probability block for {child!r} names an undeclared variable")
        k = len(states[child])
        n_cfg = 1
        for p in pars:
            n_cfg *= len(states[p])
        table = torch.full((n_cfg, k), float("nan"), dtype=torch.float64)
        body = body.strip()
        if body.startswith("table"):
            vals = _floats(body[len("table"):].rstrip(";"))
            if len(vals) != n_cfg * k:
                raise ValueError(f"table for {child!r} has {len(vals)} values, expected {n_cfg * k}")
            # BIF tables list the child's states slowest, parent configurations fastest
            table = torch.tensor(vals, dtype=torch.float64).reshape(k, n_cfg).T.contiguous()
        else:
            for cfg_s, probs_s in _ROW.findall(body):
                cfg_states = [s.strip() for s in cfg_s.split(",")]
                idx = 0
                for p, s in zip(pars, cfg_states):
                    idx = idx * len(states[p]) + states[p].index(s)
                probs = _floats(probs_s)
                if len(probs) != k:
                    raise ValueError(f"row ({cfg_s}) of {child!r} has {len(probs)} probabilities")
                table[idx] = torch.tensor(probs, dtype=torch.float64)
            if "default" in body:
                raise ValueError(f"'default' rows are not supported ({child!r})")
        if torch.isnan(table).any():
            raise ValueError(f"the CPT of {child!r} is incomplete")
        parents[child] = pars
        cpts[child] = table / table.sum(dim=1, keepdim=True)
    missing = [v for v in states if v not in cpts]
    if missing:
        raise ValueError(f"no probability block for {missing[:5]}")
    return BayesianNetwork(states, parents, cpts)
