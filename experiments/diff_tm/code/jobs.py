"""Every setting and the job list of every phase. ``python code/jobs.py`` writes SETTINGS.md,
``python code/jobs.py <phase>`` prints the job names.

Phases (plan: torchtsetlin_plans/experiments/diff_tm/PLAN.md, section 6)
    d1    does it learn, and does it survive thresholding? Toy problems at the base setting
          (3 seeds), and a sweep on flat MNIST with 5 000 training images held out (seed 0)
    d1b   flat MNIST, full training set, 3 seeds per clause function at the sweep setting with
          the best *thresholded* validation accuracy (``python code/report.py --choose``)
    d2    the functions that pass the D1 gate against TsetlinMachine and FuzzyTsetlinMachine on flat
          MNIST, Fashion-MNIST (20 / 200 / 2 000 clauses per class, 3 seeds) and CIFAR-10 (seed 0)
D3 and later are defined after d2.
"""
import json
import os
import sys
from pathlib import Path

PROG = Path(__file__).resolve().parent.parent
RESULTS = PROG / "results" / "runs"
CHOICE = PROG / "results" / "choice_d1.json"
SEEDS = (0, 1, 2)
FUNCTIONS = ("smooth", "linear", "ste", "graft")
# dataset -> clauses per class, epochs, batch, base learning rate, base sparsity penalty
DATA = {"fmnist": dict(clauses=200, epochs=60, batch=128, lr=0.01, lam=1e-4),
        "cifar10": dict(clauses=2000, epochs=60, batch=128, lr=0.01, lam=1e-4),
        "xor": dict(clauses=20, epochs=60, batch=100, lr=0.05, lam=1e-3),
        "parity": dict(clauses=40, epochs=100, batch=100, lr=0.05, lam=1e-3),
        "mnist": dict(clauses=200, epochs=30, batch=128, lr=0.01, lam=1e-4)}
SWEEP = dict(lr=(0.003, 0.01, 0.03), t=(1.0, 0.5), lam=(0.0, 1e-4, 1e-3))      # flat MNIST, seed 0, per function
LINEAR_LF = (1, 8)          # the linear clause: the ordinary clause and a fuzzy one (exported as FuzzyTsetlinMachine)
# The standard machine at the same size in experiments/fuzzy_tm (tt_mnist_c200_gpu_s0, untuned): the D1 gate.
MNIST_REFERENCE = 93.37


if os.environ.get("DTM_TINY") == "1":        # a dry run of the whole chain in minutes (tests of run_session.sh only)
    SEEDS = (0,)
    DATA = {k: dict(v, epochs=2, clauses=min(v["clauses"], 20)) for k, v in DATA.items()}
    SWEEP = dict(lr=(0.01,), t=(1.0,), lam=(1e-4,))
    MNIST_REFERENCE = 0.0
TINY = os.environ.get("DTM_TINY") == "1"


def job(phase, ds, fn, seed, val=False, LF=1, t=1.0, **over):
    b = dict(DATA[ds], **over)
    tag = (f"{ds}_{fn}" + (f"{LF}" if fn == "linear" else "") + f"_c{b['clauses']}_lr{b['lr']:g}_t{t:g}_lam{b['lam']:g}"
           + ("_val" if val else "") + f"_s{seed}")
    j = dict(tag=tag, phase=phase, model="diff", dataset=ds, clause=fn, seed=seed, val=val, LF=LF, t=t, loss="ce", tau=1.0,
             ste_backward="identity", and_backward="exp", clause_weights=False, optimizer="adam", **b)
    return dict(j, subset=3000) if TINY else j


def variants():
    """(function, tolerance) pairs: the linear clause is run with tolerance 1 and 8."""
    return [(fn, lf) for fn in FUNCTIONS for lf in (LINEAR_LF if fn == "linear" else (1,))]


def d1():
    out = [job("d1", ds, fn, s) for ds in ("xor", "parity") for fn in FUNCTIONS for s in SEEDS]
    for fn, lf in variants():
        for lr in SWEEP["lr"]:
            for t in SWEEP["t"]:
                for lam in SWEEP["lam"]:
                    out.append(job("d1", "mnist", fn, 0, val=True, LF=lf, t=t, lr=lr, lam=lam))
    return out


def choice():
    try:
        return json.loads(CHOICE.read_text())
    except FileNotFoundError:
        return None


def d1b():
    ch = choice()
    if ch is None:
        return []
    return [job("d1b", "mnist", c["clause"], s, LF=c["LF"], t=c["t"], lr=c["lr"], lam=c["lam"])
            for c in ch["settings"] for s in SEEDS]


# ---------------------------------------------------------------------------- D2: against the automata, flat
D2_CLAUSES = (20, 200, 2000)
D2_EPOCHS = 60
GATE_MARGIN = 1.0                 # a function goes on to d2 if its thresholded validation accuracy is within this of the reference
D2_MAX_FUNCTIONS = 2
# Automata references trained in this harness on the same arrays (settings of experiments/fuzzy_tm):
TM_SET = {20: dict(T=10, s=10.0), 200: dict(T=25, s=10.0), 2000: dict(T=50, s=10.0)}
FUZZY_SET = {20: dict(T=16, s=800.0, L=150, LF=75), 200: dict(T=28, s=200.0, L=16, LF=8), 2000: dict(T=64, s=400.0, L=12, LF=4)}
REF_EPOCHS, REF_BATCH = 100, 50
CIFAR_CLAUSES = (2000, 4000)      # flat CIFAR-10; the automata references are the runs of experiments/cifar10_fuzzy


if TINY:
    D2_CLAUSES, D2_EPOCHS, REF_EPOCHS, CIFAR_CLAUSES = (20,), 2, 2, (20,)


def passed():
    """The functions of the d1 choice that pass the gate, best first, at most two."""
    ch = choice()
    if ch is None:
        return []
    ok = [c for c in ch["settings"] if c["val_hard_acc"] >= MNIST_REFERENCE - GATE_MARGIN]
    return sorted(ok, key=lambda c: -c["val_hard_acc"])[:D2_MAX_FUNCTIONS]


def ref_job(model, ds, clauses, seed):
    p = TM_SET[clauses] if model == "tm" else FUZZY_SET[clauses]
    j = dict(tag=f"ref_{model}_{ds}_c{clauses}_s{seed}", phase="d2", model=model, dataset=ds, clauses=clauses, seed=seed,
             val=False, epochs=REF_EPOCHS, batch=REF_BATCH, clause=model, **p)
    return dict(j, subset=3000) if TINY else j


def d2():
    fns = passed()
    out = []
    for ds in ("mnist", "fmnist"):
        for n in D2_CLAUSES:
            for s in SEEDS:
                out += [job("d2", ds, c["clause"], s, LF=c["LF"], t=c["t"], lr=c["lr"], lam=c["lam"], clauses=n,
                            epochs=D2_EPOCHS, **DATA_D2) for c in fns]
                out += [ref_job("tm", ds, n, s), ref_job("fuzzy", ds, n, s)]
    for n in CIFAR_CLAUSES:
        out += [job("d2", "cifar10", c["clause"], 0, val=True, LF=c["LF"], t=c["t"], lr=c["lr"], lam=c["lam"], clauses=n,
                    epochs=D2_EPOCHS, **DATA_D2) for c in fns]
    return out if fns else []


DATA_D2 = dict(batch=128)


def smoke():
    out = [job("smoke", "xor", fn, 0, epochs=3) for fn in FUNCTIONS]
    out += [job("smoke", "mnist", fn, 0, val=True, LF=lf, epochs=1) for fn, lf in variants()]
    out += [job("smoke", "fmnist", "ste", 0, epochs=1), job("smoke", "cifar10", "ste", 0, val=True, epochs=2, clauses=20),
            dict(ref_job("tm", "mnist", 20, 0), phase="smoke", epochs=2), dict(ref_job("fuzzy", "fmnist", 20, 0), phase="smoke", epochs=2),
            dict(cv_job("cv", 0.01, 1e-4, "max", 1.0, 0.0, 20, 0, 1), phase="smoke"),
            dict(cv_job("cv", 0.01, 1e-4, "lse", 0.25, 0.05, 20, 0, 1), phase="smoke"),
            dict(ctm_job(20, 0), phase="smoke", epochs=2)]
    return [dict(j, tag="smoke_" + j["tag"], subset=4000) for j in out]


# ---------------------------------------------------------------------------- ab: stochastic gates (ablation)
# Idea note torchtsetlin_plans/experiments/diff_tm/stochastic_memory_and_backpropagation_in_tsetlin_machines.md.
# Arms: (name, clause function, substitute for the threshold). "ste-sig" with noise is the straight-through
# binary concrete of the note, "smooth" with noise the relaxed binary concrete, "graft" with noise samples the
# gates forward and takes the gradient of their mean clause. The MNIST setting of an arm is the D1 choice of
# its function (ste-sig: that of ste). Noise scales: absolute for ste (its weights live in [-1, 1]), in units
# of the temperature for the others (1 = Bernoulli(sigma(w / t)) exactly). "anneal": linearly to 0.
AB_ARMS = (("ste", "ste", "identity"), ("ste-sig", "ste", "sigmoid"), ("graft", "graft", "identity"), ("smooth", "smooth", "identity"))
AB_NOISE = {"ste": ((0.02, False), (0.05, False), (0.1, False), (0.05, True), (0.1, True)),
            "other": ((0.25, False), (0.5, False), (1.0, False), (1.0, True))}       # x temperature
AB_MNIST = {"ste": dict(lr=0.01, t=0.5, lam=1e-4), "graft": dict(lr=0.01, t=0.5, lam=0.0), "smooth": dict(lr=0.03, t=1.0, lam=1e-3)}


def ab_job(ds, arm, fn, sb, seed, g, anneal, **kw):
    j = job("ab", ds, fn, seed, **kw)
    if sb == "identity" and not g:
        return dict(j, arm=arm, gate_noise=0.0, anneal=False)       # the tag of the d1 run: its record is the control
    tag = j["tag"] + ("_sig" if sb == "sigmoid" else "") + (f"_g{g:g}" + ("a" if anneal else "") if g else "")
    return dict(j, tag=tag, arm=arm, ste_backward=sb, gate_noise=g, anneal=anneal)


def ab():
    out = []
    for arm, fn, sb in AB_ARMS:
        for ds in ("xor", "parity", "mnist"):
            kw = dict(val=True, **AB_MNIST[fn]) if ds == "mnist" else {}
            t = kw.get("t", 1.0)
            noise = [(0.0, False)] + [(g if arm == "ste" else g * t, a) for g, a in AB_NOISE["ste" if arm == "ste" else "other"]]
            out += [ab_job(ds, arm, fn, sb, s, g, a, **kw) for g, a in noise for s in SEEDS]
    return out


# ---------------------------------------------------------------------------- sc: stochastic machines on CIFAR-10
# Flat CIFAR-10 (3-level colour thermometer), seed 0, with and without augmentation (crop after padding 4,
# flip, on the raw image, encoded again per batch), early stopping on the validation split. The arms are the
# best noise scale of each hard-gate arm of phase ab and the two noise-free controls, at the D1 setting of
# their function. A stochastic arm is selected and stopped on the accuracy of its expected machine (the
# limit of many firings: no sampling noise in the selection); a control on its thresholded accuracy.
SC_CLAUSES = (1000, 2000, 4000)
SC_EARLY = dict(patience=75, min_epochs=75, max_epochs=1000, time_cap_h=96.0)
SC_ARMS = (("ste", "ste", "identity", 0.0), ("ste", "ste", "identity", 0.05), ("ste-sig", "ste", "sigmoid", 0.125),
           ("graft", "graft", "identity", 0.0), ("graft", "graft", "identity", 0.25))
if TINY:
    SC_CLAUSES, SC_EARLY = (20,), dict(patience=2, min_epochs=2, max_epochs=6, time_cap_h=1.0)


def sc():
    out = []
    for n in SC_CLAUSES:
        for aug in (True, False):
            for arm, fn, sb, g in SC_ARMS:
                j = ab_job("cifar10", arm, fn, sb, 0, g, False, val=True, clauses=n, epochs=SC_EARLY["max_epochs"],
                           batch=128, **AB_MNIST[fn])
                out.append(dict(j, phase="sc", tag="sc_" + j["tag"] + ("_aug" if aug else ""), aug=aug, early=SC_EARLY,
                                select="expected_acc" if g else "hard_acc"))
    return out


# ---------------------------------------------------------------------------- cv / cv2: convolutional ste, Fashion-MNIST
# ConvDiffTM (code/convdifftm.py): the straight-through clause on 10x10 windows with position bits (the
# layout of ConvTsetlinMachine; the window and the bits of experiments/conv_fuzzy_tm), exported to
# ConvTsetlinMachine and evaluated by the library. cv: a sweep at 200 clauses per class on the
# validation split (5 000 training images held out), seed 0; python code/report.py --choose-cv picks the
# setting with the best thresholded validation accuracy. cv2: that setting at 20 / 200 / 2 000 clauses
# per class, 3 seeds, against ConvTsetlinMachine trained in this harness on the same arrays, both
# reported as the test accuracy at the best validation epoch (and at the last epoch).
CHOICE_CV = PROG / "results" / "choice_cv.json"
CONV = dict(conv=True, input_shape=[1, 28, 28], patch_size=10, position_encoding=True)
CV_SWEEP = dict(lr=(0.003, 0.01, 0.03), lam=(1e-4, 1e-3), orb=(("max", 1.0), ("lse", 0.25)), noise=(0.0, 0.05))
CV_T, CV_EPOCHS, CV_BATCH = 0.5, 30, 128
CV2_CLAUSES, CV2_EPOCHS = (20, 200, 2000), 60
# ConvTsetlinMachine: the reference setting of experiments/conv_fuzzy_tm e2 (weighted, T = 2.5 x clauses, s 5, batch 32)
CTM_SET = dict(weighted=True, T_per_clause=2.5, s=5.0, batch=32)
if TINY:
    CV_SWEEP = dict(lr=(0.01,), lam=(1e-4,), orb=(("max", 1.0),), noise=(0.0, 0.05))
    CV_EPOCHS, CV2_CLAUSES, CV2_EPOCHS = 2, (20,), 2


def cv_job(phase, lr, lam, orb, tau, g, clauses, seed, epochs):
    j = job(phase, "fmnist", "ste", seed, val=True, t=CV_T, lr=lr, lam=lam, clauses=clauses, epochs=epochs, batch=CV_BATCH)
    tag = (f"{phase}_" + j["tag"].replace("_val_", f"_{orb}" + (f"{tau:g}" if orb == "lse" else "") + (f"_g{g:g}" if g else "") + "_val_"))
    return dict(j, **CONV, tag=tag, arm="conv-ste", or_backward=orb, or_tau=tau, gate_noise=g, anneal=False)


def cv():
    return [cv_job("cv", lr, lam, orb, tau, g, DATA["fmnist"]["clauses"] if not TINY else 20, 0, CV_EPOCHS)
            for lr in CV_SWEEP["lr"] for lam in CV_SWEEP["lam"] for orb, tau in CV_SWEEP["orb"] for g in CV_SWEEP["noise"]]


def choice_cv():
    try:
        return json.loads(CHOICE_CV.read_text())
    except FileNotFoundError:
        return None


def ctm_job(clauses, seed):
    p = CTM_SET
    j = dict(tag=f"cv2_ref_ctm_fmnist_c{clauses}_s{seed}", phase="cv2", model="ctm", dataset="fmnist", clauses=clauses,
             seed=seed, val=True, epochs=CV2_EPOCHS, batch=p["batch"], clause="ctm", T=p["T_per_clause"] * clauses, s=p["s"],
             weighted=p["weighted"], **{k: v for k, v in CONV.items() if k != "conv"})
    return dict(j, subset=3000) if TINY else j


def cv2():
    ch = choice_cv()
    if ch is None:
        return []
    c = ch["setting"]
    out = []
    for n in CV2_CLAUSES:
        for s in SEEDS:
            out += [cv_job("cv2", c["lr"], c["lam"], c["or_backward"], c["or_tau"], c["gate_noise"], n, s, CV2_EPOCHS),
                    ctm_job(n, s)]
    return out


PHASES = dict(d1=d1, d1b=d1b, d2=d2, smoke=smoke, ab=ab, sc=sc, cv=cv, cv2=cv2)


def jobs(phase):
    return PHASES[phase]()


def table():
    L = ["# Settings (generated by `python code/jobs.py`, do not edit)", "",
         "Every run: `DiffTM` (code/difftm.py), Adam, cross-entropy on the class sums, no clause weights, straight-through "
         "pass with the clipped identity and the `exp` substitute for the AND. The headline number is the accuracy of the "
         "thresholded model, evaluated by the library after `to_tsetlin()`.", "",
         "| Data | Clauses per class | Epochs | Batch | Base learning rate | Base sparsity penalty |", "|---|---|---|---|---|---|"]
    L += [f"| {d} | {v['clauses']} | {v['epochs']} | {v['batch']} | {v['lr']:g} | {v['lam']:g} |" for d, v in DATA.items()]
    L += ["", "## d1", "",
          f"- Noisy XOR and parity: the four clause functions {list(FUNCTIONS)} at the base setting, seeds {list(SEEDS)}, test accuracy.",
          f"- Flat MNIST, 5 000 training images held out, seed 0: every function (the linear clause with tolerance "
          f"{list(LINEAR_LF)}) at learning rate {list(SWEEP['lr'])} x temperature {list(SWEEP['t'])} x sparsity penalty "
          f"{list(SWEEP['lam'])}. Validation accuracy of the thresholded model decides.", "",
          f"Gate (plan section 7): at least one function within 1 pp of the standard machine at the same size "
          f"({MNIST_REFERENCE} %, `experiments/fuzzy_tm`) after thresholding, with a threshold gap of at most 2 pp, and Noisy XOR solved.", "",
          "## d1b", "", "Flat MNIST, full training set, seeds " + str(list(SEEDS)) + " per function at its chosen sweep setting, test accuracy. "
          + ("Not chosen yet." if choice() is None else f"Chosen: {choice()['settings']}"), "",
          "## d2: against the automata, flat inputs", "",
          f"The functions of the d1 choice whose thresholded validation accuracy is within {GATE_MARGIN:g} pp of {MNIST_REFERENCE} % "
          f"(at most {D2_MAX_FUNCTIONS}, best first), at their d1 setting. " + ("Not chosen yet." if choice() is None else f"Passed: {[c['clause'] + (str(c['LF']) if c['clause'] == 'linear' else '') for c in passed()]}"), "",
          f"- MNIST and Fashion-MNIST, {list(D2_CLAUSES)} clauses per class, seeds {list(SEEDS)}, {D2_EPOCHS} epochs, test accuracy of the "
          "thresholded model at the last epoch.",
          f"- References trained here on the same arrays, {REF_EPOCHS} epochs at batch {REF_BATCH}: `TsetlinMachine` ({TM_SET}) and "
          f"`FuzzyTsetlinMachine` ({FUZZY_SET}).",
          f"- Flat CIFAR-10 (3-level colour thermometer), {list(CIFAR_CLAUSES)} clauses per class, seed 0, {D2_EPOCHS} epochs: test accuracy "
          "of the thresholded model at its best validation epoch. References: the runs of `experiments/cifar10_fuzzy` "
          "(`results/reference.json`).", "",
          "## ab: stochastic gates (ablation)", "",
          "Logistic noise of scale g on every weight before the threshold while training: the gate is included with "
          "probability sigma(w / g). Noisy XOR, parity (base setting) and flat MNIST (200 clauses per class, validation "
          f"split, the D1 setting of the function), seeds {list(SEEDS)}. Arms: " + "; ".join(
              f"`{a}` at " + ", ".join(f"{g:g}{' annealed' if an else ''}" for g, an in AB_NOISE["ste" if a == "ste" else "other"])
              + ("" if a == "ste" else " x temperature") for a, _, _ in AB_ARMS) + "; each with its noise-free control.", "",
          "## sc: stochastic machines on flat CIFAR-10", "",
          f"3-level colour thermometer, seed 0, batch 128, {list(SC_CLAUSES)} clauses per class, with and without augmentation "
          "(random crop after padding 4 and horizontal flip on the raw image, encoded again per batch). Arms (arm, noise "
          "scale): " + ", ".join(f"`{a}` {g:g}" for a, _, _, g in SC_ARMS) + ". Early stopping: " + ", ".join(
              f"{k} {v}" for k, v in SC_EARLY.items()) + ". Selection on the validation split: the expected machine's "
          "accuracy for a stochastic arm, the thresholded accuracy for a control (noise 0). Reported: test accuracy at the "
          "selected epoch for one firing, 8 firings, the expected machine and the frozen model. Checkpoints every "
          "`DTM_CKPT` epochs (25) in `models/`; an interrupted run continues from its last one.", "",
          "## cv: convolutional ste on Fashion-MNIST (sweep)", "",
          f"`ConvDiffTM` (code/convdifftm.py), 10x10 windows with position bits, adaptive Gaussian threshold bits, "
          f"{DATA['fmnist']['clauses']} clauses per class, 5 000 training images held out, seed 0, {CV_EPOCHS} epochs, batch "
          f"{CV_BATCH}, temperature {CV_T:g}: learning rate {list(CV_SWEEP['lr'])} x sparsity penalty {list(CV_SWEEP['lam'])} x "
          f"OR substitute {[o if o == 'max' else f'{o} (tau {t:g})' for o, t in CV_SWEEP['orb']]} x gate noise "
          f"{list(CV_SWEEP['noise'])} (frozen model evaluated). Thresholded validation accuracy at the last epoch decides "
          "(`python code/report.py --choose-cv`).", "",
          "## cv2: convolutional ste against ConvTsetlinMachine", "",
          f"The cv choice at {list(CV2_CLAUSES)} clauses per class, seeds {list(SEEDS)}, {CV2_EPOCHS} epochs, validation split as in "
          f"cv. Reference: `ConvTsetlinMachine` on the same arrays and windows, {'weighted, ' if CTM_SET['weighted'] else ''}"
          f"T = {CTM_SET['T_per_clause']:g} x clauses, s {CTM_SET['s']:g}, batch {CTM_SET['batch']}, {CV2_EPOCHS} epochs (the "
          "setting of `experiments/conv_fuzzy_tm` e2). Reported: test accuracy at the best validation epoch, and at the last. "
          + ("Not chosen yet." if choice_cv() is None else f"Chosen: {choice_cv()['setting']}"), "",
          "| Phase | Runs |", "|---|---|"] + [f"| {p} | {len(jobs(p))} |" for p in ("d1", "d1b", "d2", "ab", "sc", "cv", "cv2")]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("\n".join(j["tag"] for j in jobs(sys.argv[1])))
    else:
        (PROG / "SETTINGS.md").write_text(table())
        print(table())
