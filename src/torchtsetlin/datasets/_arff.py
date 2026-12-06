"""A small reader for dense ARFF files (the OpenML download format).

Supports numeric (``numeric``/``real``/``integer``) and nominal (``{a, b, c}``) attributes,
``?`` for missing values and quoted names/values. Nominal values are returned as integer
codes in the order the header declares them; missing values become ``NaN``.
"""

from __future__ import annotations

import re
from typing import List, NamedTuple, Optional

import numpy as np

__all__ = ["ArffData", "read_arff"]


class ArffData(NamedTuple):
    names: List[str]
    nominal: List[Optional[List[str]]]  # categories per column, None for numeric columns
    values: np.ndarray  # (N, F) float64; nominal columns hold category codes


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        return s[1:-1]
    return s


def _split_values(line: str) -> List[str]:
    if "'" not in line and '"' not in line:
        return line.split(",")
    out, cur, quote = [], [], None
    for ch in line:
        if quote:
            if ch == quote:
                quote = None
            cur.append(ch)
        elif ch in "'\"":
            quote = ch
            cur.append(ch)
        elif ch == ",":
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


_ATTR = re.compile(r"^@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)$", re.IGNORECASE)


def read_arff(path) -> ArffData:
    names: List[str] = []
    nominal: List[Optional[List[str]]] = []
    rows: List[List[float]] = []
    lookups: List[Optional[dict]] = []
    in_data = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("%"):
                continue
            if not in_data:
                low = line.lower()
                if low.startswith("@attribute"):
                    m = _ATTR.match(line)
                    if m is None:
                        raise ValueError(f"cannot parse ARFF attribute line: {line!r}")
                    names.append(_unquote(m.group(1)))
                    kind = m.group(2).strip()
                    if kind.startswith("{"):
                        # quote-aware: a quoted category may contain a comma (issue #64)
                        cats = [_unquote(c) for c in _split_values(kind.strip().strip("{}"))]
                        nominal.append(cats)
                        lookups.append({c: float(i) for i, c in enumerate(cats)})
                    elif kind.lower() in ("numeric", "real", "integer"):
                        nominal.append(None)
                        lookups.append(None)
                    else:
                        raise ValueError(f"unsupported ARFF attribute type {kind!r} for {names[-1]!r}")
                elif low.startswith("@data"):
                    in_data = True
                continue
            if line.startswith("{"):
                raise ValueError("sparse ARFF data is not supported")
            vals = _split_values(line)
            if len(vals) != len(names):
                raise ValueError(f"ARFF row has {len(vals)} values, header declares {len(names)}")
            row = []
            for v, lut in zip(vals, lookups):
                v = _unquote(v)
                if v == "?":
                    row.append(float("nan"))
                elif lut is None:
                    row.append(float(v))
                else:
                    if v not in lut:
                        raise ValueError(f"value {v!r} is not a declared category")
                    row.append(lut[v])
            rows.append(row)
    if not in_data:
        raise ValueError("no @data section in ARFF file")
    values = np.asarray(rows, dtype=np.float64).reshape(len(rows), len(names))
    return ArffData(names, nominal, values)
