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
    ref = TM[ds] if path == "A" else DIFF[ds]
    b = dict(ref, **over)
    changed = "".join(f"_{k}{b[k]:g}" for k in ("T", "s", "lam", "budget") if k in b and b[k] != ref.get(k))   # only non-default settings
    tag = (f"{path}_{ds}_c{b['clauses']}_" + ("base" if kind == "none" else f"{kind}{'-shuf' if shuffled else ''}_j{strength:g}")
           + changed + f"_s{seed}")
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


# ---------------------------------------------------------------------------- div: the diversity follow-up
# The pilot left one candidate: the diversity coupling (shorter, less overlapping clauses; +1.7 pp on MNIST
# with the automata against an untuned baseline). Three seeds, and the controls that decide whether it is
# more than a sparsity knob:
#   Path A, MNIST: the uncoupled machine on a T x s grid (the same grid with the coupling: equal tuning
#           budget), and the uncoupled machine with a literal budget at the coupled clause lengths.
#   Path A, Fashion-MNIST: base and coupling (the pilot lost accuracy there).
#   Path B, MNIST / Fashion-MNIST / CIFAR-10: the uncoupled model over sparsity penalties (its accuracy
#           against clause length) and the coupling at the base penalty.
DIV_SEEDS = (0, 1, 2)
DIV_T, DIV_S = (10, 25, 50), (3.0, 5.0, 10.0)
DIV_BUDGET = (75, 30)                    # the clause lengths the coupling reached on MNIST in the pilot
DIV_LAM = (3e-4, 1e-3, 3e-3, 1e-2)       # Path B: stronger sparsity penalties than the base 1e-4
DIV_J = (0.1, 1.0)


def div():
    out = []
    for s in DIV_SEEDS:
        for T in DIV_T:
            for sp in DIV_S:
                out.append(job("div", "A", "mnist", seed=s, T=T, s=sp))
                out.append(job("div", "A", "mnist", "diversity", 0.1, seed=s, T=T, s=sp))
        out.append(job("div", "A", "mnist", "diversity", 1.0, seed=s))
        out += [job("div", "A", "mnist", seed=s, budget=b) for b in DIV_BUDGET]
        out.append(job("div", "A", "fmnist", seed=s))
        out += [job("div", "A", "fmnist", "diversity", j, seed=s) for j in (0.01, 0.1)]
    for ds in ("mnist", "fmnist", "cifar10"):
        for s in DIV_SEEDS:
            out.append(job("div", "B", ds, seed=s))
            out += [job("div", "B", ds, seed=s, lam=lam) for lam in DIV_LAM]
            out += [job("div", "B", ds, "diversity", j, seed=s) for j in DIV_J]
    return out


def smoke():
    return [dict(job("smoke", p, ds, k, STRENGTH[p][k][1] if k != "none" else 0.0, epochs=2, clauses=20), subset=3000)
            for p in ("A", "B") for ds in ("mnist", "cifar10") for k in ("none",) + KINDS]


PHASES = dict(pilot=pilot, div=div, smoke=smoke)


def jobs(phase):
    return PHASES[phase]()


if __name__ == "__main__":
    print("\n".join(j["tag"] for j in jobs(sys.argv[1] if len(sys.argv) > 1 else "pilot")))
