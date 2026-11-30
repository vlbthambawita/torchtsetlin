"""Every setting and the job list of every phase (GitHub #30). ``python code/jobs.py`` writes
SETTINGS.md, ``python code/jobs.py <phase>`` prints the job names.

Phases
    price   a few timed updates of the largest shapes (seconds per epoch, memory); not results
    e1      MNIST and Fashion-MNIST with a validation split: the three patch rules, and a small
            sweep of s, the tolerance and the literal limit. Chooses the setting of e2
    e2      against ConvTsetlinMachine at the same clause counts: MNIST, Fashion-MNIST (3 seeds,
            full training set, test accuracy at the last epoch) and CIFAR-10 (seed 0, the
            reference programme's split and early stopping, test accuracy at the best-validation
            epoch)
E3 (ablation) and E4 (batch size) of the issue start from the best row of e2 and are defined
after it.
"""
import json
import sys
from pathlib import Path

PROG = Path(__file__).resolve().parent.parent
RESULTS = PROG / "results" / "runs"
CHOICE = PROG / "results" / "choice.json"
SEEDS = (0, 1, 2)
IMG = ("mnist", "fmnist")
IMG_KW = dict(patch=10, position=True, batch=32, epochs=30)                 # benchmark B7 / B8's window and epochs
CIFAR_KW = dict(patch=3, position=True, batch=32)                           # TM_CIFAR, group grid
EARLY = dict(patience=25, min_epochs=30, max_epochs=500, time_cap_h=24.0)   # the CIFAR-10 reference's rule
# Fuzzy settings to start from (proposals; a 3-epoch local pilot on MNIST chose the centre):
# T = 6.5 clauses^0.3 (close to Tsetlin.jl's MNIST settings), s 50, tolerance 4, limit 32.
BASE = dict(s=50.0, LF=4, L=32)
SWEEP_S = (10.0, 50.0, 200.0)
SWEEP_LF_L = ((2, 16), (4, 32), (8, 32), (16, 64))
RULES = ("uniform", "best", "weighted")


def fuzzy_T(clauses):
    return round(6.5 * clauses ** 0.3)        # 16, 32, 64 at 20, 200, 2 000: close to Tsetlin.jl's 16, 28, 64


def fuzzy(phase, ds, clauses, seed, rule="uniform", weights=False, val=False, T_mult=1.0, drop=0.0, negatives="all",
          early=None, ckpt_every=10, aug=False, **over):
    p = dict(BASE, T=round(T_mult * fuzzy_T(clauses)), **over)
    kw = CIFAR_KW if ds == "cifar10" else IMG_KW
    tag = (f"fz_{ds}_c{clauses}_T{p['T']}_s{p['s']:g}_LF{p['LF']}_L{p['L']}_{rule}" + ("_w" if weights else "")
           + (f"_dc{drop:g}" if drop else "") + ("_neg1" if negatives == "one" else "") + ("_aug" if aug else "")
           + ("_long" if early else "") + ("_val" if val and ds != "cifar10" else "") + f"_s{seed}")
    j = dict(tag=tag, phase=phase, model="fuzzy", dataset=ds, clauses=clauses, seed=seed, rule=rule, weights=weights,
             val=val or ds == "cifar10", drop=drop, negatives=negatives, ckpt_every=ckpt_every, T_mult=T_mult, aug=aug, **p, **kw)
    if early:
        j["early"] = early
    return j


def conv(phase, ds, clauses, seed):
    """The ordinary ConvTsetlinMachine at its reference setting: weighted, s 5; T = 2.5 x clauses on
    MNIST / Fashion-MNIST (benchmark B7 / B8: 2 000 clauses, T 5 000) and 1.5 x clauses with a
    literal budget of 32 on CIFAR-10 (TM_CIFAR grid: 2 000 clauses, T 3 000)."""
    cif = ds == "cifar10"
    kw = CIFAR_KW if cif else IMG_KW
    T = round((1.5 if cif else 2.5) * clauses)
    return dict(tag=f"conv_{ds}_c{clauses}_T{T}_s5_s{seed}", phase=phase, model="conv", dataset=ds, clauses=clauses,
                seed=seed, T=T, s=5.0, L=32 if cif else None, val=cif, **kw)


def e1():
    out = []
    for ds in IMG:
        for c in (20, 200):
            out += [fuzzy("e1", ds, c, s, rule=r, val=True) for r in RULES for s in SEEDS]
        out += [fuzzy("e1", ds, 200, 0, val=True, s=sv, LF=lf, L=lim) for sv in SWEEP_S for lf, lim in SWEEP_LF_L]
    seen, uniq = set(), []
    for j in out:
        if j["tag"] not in seen:
            seen.add(j["tag"])
            uniq.append(j)
    return uniq


def choice():
    """The setting e1 chose (written by ``python code/report.py --choose``), else the proposal."""
    try:
        return json.loads(CHOICE.read_text())
    except FileNotFoundError:
        return dict(rule="uniform", **BASE, source="proposal (e1 has not chosen yet)")


def e2():
    ch = choice()
    kw = dict(rule=ch["rule"], s=ch["s"], LF=ch["LF"], L=ch["L"])
    out = []
    for ds in IMG:
        for c in (20, 200, 2000):
            out += [fuzzy("e2", ds, c, s, **kw) for s in SEEDS] + [conv("e2", ds, c, s) for s in SEEDS]
    for c in (200, 2000, 8000):
        out += [fuzzy("e2", "cifar10", c, 0, **kw), conv("e2", "cifar10", c, 0)]
    return out


# ---------------------------------------------------------------------------- CIFAR-10, best result
CHOICE_CIFAR = PROG / "results" / "choice_cifar.json"
C1_CLAUSES = 2000
C2_CLAUSES = (8000, 16000, 32000)
LONG = dict(patience=40, min_epochs=40, max_epochs=600, time_cap_h=96.0)     # c2: longer than the reference's rule


def c1_arms():
    """One change at a time from the setting e1 chose, at 2 000 clauses per class. T is the least
    known value on CIFAR-10 (the ordinary ConvTM uses 1.5 x clauses), hence three of them."""
    ch = choice()
    base = dict(rule=ch["rule"], s=ch["s"], LF=ch["LF"], L=ch["L"])
    other = "best" if ch["rule"] != "best" else "uniform"
    return [("base", base), ("T x2", dict(base, T_mult=2.0)), ("T x4", dict(base, T_mult=4.0)),
            ("T x8", dict(base, T_mult=8.0)), ("s 200", dict(base, s=200.0)), ("s 10", dict(base, s=10.0)),
            ("tolerance 8", dict(base, LF=8)), ("tolerance 2, limit 16", dict(base, LF=2, L=16)),
            ("tolerance 8, limit 64", dict(base, LF=8, L=64)), (f"patch rule {other}", dict(base, rule=other)),
            ("clause dropout 0.25", dict(base, drop=0.25)), ("one negative class", dict(base, negatives="one")),
            ("clause weights, T x8", dict(base, weights=True, T_mult=8.0)),
            ("augmentation (crop with padding 4, flip)", dict(base, aug=True))]


def c1():
    return [dict(fuzzy("c1", "cifar10", C1_CLAUSES, 0, **kw), arm=name) for name, kw in c1_arms()]


def choice_cifar():
    """The c1 arm with the best validation accuracy (``python code/report.py --choose-cifar``)."""
    try:
        return json.loads(CHOICE_CIFAR.read_text())
    except FileNotFoundError:
        return None


def c2():
    """The chosen c1 setting at 8 000, 16 000 and 32 000 clauses per class with a longer stopping
    rule, each also with clause dropout 0.25 (the ordinary ConvTM's best runs use it)."""
    ch = choice_cifar()
    if ch is None:
        return []
    kw = {k: ch[k] for k in ("rule", "s", "LF", "L", "T_mult", "weights", "negatives")}
    kw["aug"] = ch.get("aug", False)
    out = []
    for c in C2_CLAUSES:
        for drop in sorted({ch["drop"], 0.25}):
            out.append(fuzzy("c2", "cifar10", c, 0, drop=drop, early=LONG, ckpt_every=2, **kw))
    return out


def price():
    ch = choice()
    kw = dict(rule=ch["rule"], s=ch["s"], LF=ch["LF"], L=ch["L"])
    out = [fuzzy("price", "mnist", 2000, 0, **kw), conv("price", "mnist", 2000, 0)]
    for c in (200, 2000, 8000):
        out += [fuzzy("price", "cifar10", c, 0, **kw), conv("price", "cifar10", c, 0)]
    return [dict(j, tag="price_" + j["tag"], price_updates=40) for j in out]


def smoke():
    out = [fuzzy("smoke", "mnist", 20, 0, rule=r, val=True) for r in RULES]
    out += [fuzzy("smoke", "fmnist", 20, 0, weights=True), conv("smoke", "mnist", 20, 0),
            fuzzy("smoke", "cifar10", 20, 0), conv("smoke", "cifar10", 20, 0),
            fuzzy("smoke", "cifar10", 20, 0, drop=0.25, negatives="one", rule="best"),
            fuzzy("smoke", "cifar10", 20, 0, weights=True, T_mult=8.0, s=200.0, LF=8, L=64),
            fuzzy("smoke", "cifar10", 20, 0, aug=True)]
    return [dict(j, tag="smoke_" + j["tag"], subset=(640, 320, 320), epochs=2, early=dict(EARLY, min_epochs=2, max_epochs=2))
            for j in out]


PHASES = dict(price=price, e1=e1, e2=e2, c1=c1, c2=c2, smoke=smoke)


def jobs(phase):
    return PHASES[phase]()


def table():
    ch = choice()
    L = ["# Settings (generated by `python code/jobs.py`, do not edit)", "",
         f"Seeds: {list(SEEDS)}. Fuzzy starting point: T = 6.5 clauses^0.3, s {BASE['s']:g}, tolerance (LF) {BASE['LF']}, "
         f"literal limit {BASE['L']}.", "",
         "| Data | Input | Window | Batch | Training | Reported |", "|---|---|---|---|---|---|",
         "| MNIST | pixel >= 75 | 10x10, position bits | 32 | 30 epochs | e1: validation accuracy (5 000 held out); e2: test accuracy at the last epoch |",
         "| Fashion-MNIST | adaptive Gaussian threshold | 10x10, position bits | 32 | 30 epochs | as MNIST |",
         "| CIFAR-10 | 8-level colour thermometer | 3x3, position bits | 32 | early stopping: " + ", ".join(f"{k} {v}" for k, v in EARLY.items())
         + " | test accuracy at the best-validation epoch |", "",
         "## e1: patch rule and sweep (MNIST, Fashion-MNIST; validation accuracy decides)", "",
         f"- Patch rules {list(RULES)} at 20 and 200 clauses per class, {len(SEEDS)} seeds each, at the starting point.",
         f"- Sweep at 200 clauses per class, rule `uniform`, seed 0: s in {list(SWEEP_S)} x (LF, limit) in {list(SWEEP_LF_L)}.", "",
         f"## e2: against ConvTsetlinMachine (fuzzy setting: {ch})", "",
         "| Data | Clauses per class | Fuzzy T | ConvTM reference | Seeds |", "|---|---|---|---|---|"]
    for ds, cs, n in (("mnist", (20, 200, 2000), 3), ("fmnist", (20, 200, 2000), 3), ("cifar10", (200, 2000, 8000), 1)):
        for c in cs:
            r = conv("e2", ds, c, 0)
            L.append(f"| {ds} | {c} | {fuzzy_T(c)} | weighted, T {r['T']}, s 5" + (", budget 32" if r["L"] else "") + f" | {n} |")
    L += ["", "## c1 and c2: CIFAR-10, aiming at the best result", "",
          f"c1: one change at a time from the e1 setting at {C1_CLAUSES} clauses per class, seed 0, the reference's "
          "stopping rule. Validation accuracy decides (`python code/report.py --choose-cifar`).", "",
          "| Arm | Run |", "|---|---|"] + [f"| {j['arm']} | `{j['tag']}` |" for j in c1()]
    cc = choice_cifar()
    L += ["", f"c2: the chosen arm at {list(C2_CLAUSES)} clauses per class, with and without clause dropout 0.25, "
          "stopping rule " + ", ".join(f"{k} {v}" for k, v in LONG.items()) + ". "
          + ("Not chosen yet." if cc is None else f"Chosen: {cc}"), ""]
    L += [f"- `{j['tag']}`" for j in c2()]
    L += ["", "| Phase | Runs |", "|---|---|"] + [f"| {p} | {len(jobs(p))} |" for p in ("price", "e1", "e2", "c1", "c2")]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("\n".join(j["tag"] for j in jobs(sys.argv[1])))
    else:
        (PROG / "SETTINGS.md").write_text(table())
        print(table())
