"""Job lists. ``python code/ijobs.py <phase>`` prints the run names.

pilot   "does it work at all?" (user, 2026-12-01). Flat MNIST, Fashion-MNIST and CIFAR-10, validation
        split, seed 0, both paths: the uncoupled baseline, each coupling alone at a few strengths, and
        the spatial coupling on a shuffled neighbourhood. Not tuned; no claim is decided here.
"""
import sys
from pathlib import Path

PROG = Path(__file__).resolve().parent.parent
RESULTS = PROG / "results" / "runs"
GEOM = {"mnist": (1, 28, 28), "fmnist": (1, 28, 28), "cifar10": (9, 32, 32)}        # (channels, H, W) of the flat input
# Path A: a library TsetlinMachine (settings of experiments/diff_tm's references; CIFAR-10 untuned).
TM = {"mnist": dict(clauses=200, T=25, s=10.0, batch=50, epochs=30),
      "fmnist": dict(clauses=200, T=25, s=10.0, batch=50, epochs=30),
      "cifar10": dict(clauses=500, T=25, s=10.0, batch=64, epochs=30)}
# Path B: DiffTM with the straight-through clause at its diff_tm setting.
DIFF = {"mnist": dict(clauses=200, lr=0.01, t=0.5, lam=1e-4, batch=128, epochs=30),
        "fmnist": dict(clauses=200, lr=0.01, t=0.5, lam=1e-4, batch=128, epochs=30),
        "cifar10": dict(clauses=500, lr=0.01, t=0.5, lam=1e-4, batch=128, epochs=30)}
# Strengths. Path A: probability per batch that an automaton with field 1 moves one state.
# Path B: weight of the energy term in the loss. The grids come from 6-epoch calibration runs on MNIST
# (2026-12-01, not results): they end where the coupling visibly takes over (Path A spatial locks in
# to fully included clauses at 1, Path B spatial loses 13 pp at 1).
KINDS = ("spatial", "contradiction", "diversity")
STRENGTH = {"A": dict(spatial=(0.001, 0.003, 0.01), contradiction=(0.01, 0.1, 1.0), diversity=(0.01, 0.1, 1.0)),
            "B": dict(spatial=(1e-3, 1e-2, 1e-1), contradiction=(1e-2, 1e-1, 1.0), diversity=(1e-2, 1e-1, 1.0))}


def job(phase, path, ds, kind="none", strength=0.0, shuffled=False, seed=0, **over):
    b = dict(TM[ds] if path == "A" else DIFF[ds], **over)
    tag = f"{path}_{ds}_c{b['clauses']}_" + ("base" if kind == "none" else f"{kind}{'-shuf' if shuffled else ''}_j{strength:g}") + f"_s{seed}"
    return dict(tag=tag, phase=phase, path=path, dataset=ds, kind=kind, strength=strength, shuffled=shuffled, seed=seed, **b)


def pilot():
    out = []
    for ds in ("mnist", "fmnist", "cifar10"):
        for path in ("A", "B"):
            out.append(job("pilot", path, ds))
            for kind in KINDS:
                out += [job("pilot", path, ds, kind, j) for j in STRENGTH[path][kind]]
            out.append(job("pilot", path, ds, "spatial", STRENGTH[path]["spatial"][1], shuffled=True))
    return out


def smoke():
    return [dict(job("smoke", p, ds, k, STRENGTH[p][k][1] if k != "none" else 0.0, epochs=2, clauses=20), subset=3000)
            for p in ("A", "B") for ds in ("mnist", "cifar10") for k in ("none",) + KINDS]


PHASES = dict(pilot=pilot, smoke=smoke)


def jobs(phase):
    return PHASES[phase]()


if __name__ == "__main__":
    print("\n".join(j["tag"] for j in jobs(sys.argv[1] if len(sys.argv) > 1 else "pilot")))
