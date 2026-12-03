"""REPORT.md from results/runs/*.json; ``--choose`` also writes results/choice_d1.json (per clause
function, the MNIST sweep setting with the best thresholded validation accuracy) for phase d1b;
``--choose-cv`` writes results/choice_cv.json (the cv sweep setting with the best thresholded
validation accuracy) for phase cv2."""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobs as J  # noqa: E402


def rec(tag):
    try:
        r = json.loads((J.RESULTS / f"{tag}.json").read_text())
        return r if r.get("status") == "done" else None
    except FileNotFoundError:
        return None


def ms(v, nd=2):
    if not v:
        return ""
    return f"{st.mean(v):.{nd}f} ± {st.stdev(v):.{nd}f} ({len(v)})" if len(v) > 1 else f"{v[0]:.{nd}f} (1)"


def name(fn, lf):
    return f"{fn}, tolerance {lf}" if fn == "linear" else fn


def d2_tables():
    L = ["## D2. Against the automata, flat MNIST and Fashion-MNIST (test accuracy at the last epoch)", "",
         "Differentiable rows: the thresholded model. References: trained in this harness on the same arrays.", "",
         "| Data | Clauses per class | Model | Accuracy | Soft accuracy | Literals per clause | Train s/epoch |", "|" + "---|" * 7]
    g = defaultdict(list)
    for j in J.jobs("d2"):
        r = rec(j["tag"])
        if r is not None:
            label = {"tm": "TsetlinMachine", "fuzzy": "FuzzyTsetlinMachine"}.get(j["model"]) or "differentiable, " + name(j["clause"], j["LF"])
            g[(j["dataset"], j["clauses"], label)].append(r)
    key = lambda ds: "test_hard_acc_at_best" if ds == "cifar10" else "hard_acc"  # noqa: E731
    for ds in ("mnist", "fmnist"):
        for n in J.D2_CLAUSES:
            for (d_, n_, label), rs in sorted(g.items()):
                if (d_, n_) == (ds, n):
                    soft = "" if "Machine" in label else ms([r["soft_acc"] for r in rs])
                    L.append(f"| {ds} | {n} | {label} | {ms([r[key(ds)] for r in rs])} | {soft} | "
                             f"{ms([r['mean_clause_len'] for r in rs], 1)} | {ms([r['train_s_per_epoch_mean'] for r in rs], 1)} |")
    L += ["", "## D2. Flat CIFAR-10 (thresholded test accuracy at the best validation epoch, seed 0)", ""]
    try:
        ref = json.loads((J.PROG / "results" / "reference.json").read_text())["cifar10_flat"]
        L += ["Automata in W&B `TM_CIFAR` (`results/reference.json`): " + "; ".join(
            f"{'TsetlinMachine' if k == 'tm' else 'FuzzyTsetlinMachine'} " + ", ".join(f"{n} clauses per class {v['test_acc_at_best']:.2f} %" for n, v in sorted(d.items(), key=lambda t: int(t[0])))
            for k, d in ref.items()) + ".", ""]
    except FileNotFoundError:
        pass
    L += ["| Clauses per class | Model | Accuracy | Best validation | Soft test accuracy (last) | Literals per clause | Train s/epoch |", "|" + "---|" * 7]
    for (d_, n_, label), rs in sorted(g.items()):
        if d_ == "cifar10":
            r = rs[0]
            L.append(f"| {n_} | {label} | {r['test_hard_acc_at_best']:.2f} | {r['best_val_hard_acc']:.2f} | {r['test_soft_acc']:.2f} | "
                     f"{r['mean_clause_len']:.1f} | {r['train_s_per_epoch_mean']:.1f} |")
    return L


def ab_tables():
    """Stochastic gates (phase ab): per arm, the noise-free control first."""
    g = defaultdict(list)
    order = []
    for j in J.jobs("ab"):
        r = rec(j["tag"])
        k = (j["dataset"], j["arm"], j["gate_noise"], j["anneal"])
        if k not in order:
            order.append(k)
        if r is not None:
            g[k].append(r)
    if not any(g.values()):
        return []
    L = ["## Ablation: stochastic gates (phase `ab`)", "",
         "Logistic noise of the given scale is added to every weight before the threshold while training, one draw per "
         "gate and batch; the gate is included with probability sigma(w / scale). Frozen = the thresholded model "
         "(`w > 0`). Stochastic machine = deployed with its probabilities: every time a clause is evaluated each literal "
         "is drawn anew, included with probability sigma(w / scale) (the starting scale where it is annealed); one "
         "firing = one such evaluation per example, 8 firings = the class sums of 8 evaluations added, expected = the "
         "limit of many firings. Arms: `ste` "
         "(clipped identity), `ste-sig` (sigmoid substitute: straight-through binary concrete), `graft` (sampled "
         "clause forward, gradient of the mean clause), `smooth` (relaxed binary concrete). Undecided gates: "
         "inclusion probability between 0.05 and 0.95 at the starting noise. Accuracy in % at the last epoch, "
         "mean ± standard deviation (runs); toys on the test set, MNIST (200 clauses per class) on the validation "
         "split. Noise 0 is the control; for `ste`, `graft` and `smooth` its seed-0 MNIST record is the D1 run.", ""]
    for ds in ("xor", "parity", "mnist"):
        L += [f"### {ds}", "", "| Arm | Noise scale | Annealed to 0 | Frozen | Stochastic, one firing | 8 firings | Expected | "
              "Frozen literals per clause | Drawn literals per clause | Undecided gates |", "|" + "---|" * 10]
        for (d_, arm, gn, an) in order:
            rs = g.get((d_, arm, gn, an), [])
            if d_ != ds or not rs:
                continue
            col = lambda k, nd=2, rs=rs: ms([r[k] for r in rs if k in r], nd)  # noqa: E731
            L.append(f"| {arm} | {gn:g} | {'yes' if an else ''} | {col('hard_acc')} | {col('fire1_acc')} | {col('fire8_acc')} | "
                     f"{col('expected_acc')} | {col('mean_clause_len', 1)} | {col('sampled_clause_len', 1)} | {col('frac_undecided_gates', 4)} |")
        L.append("")
    return L


def sc_tables():
    """Stochastic machines on flat CIFAR-10 (phase sc)."""
    rows = [(j, rec(j["tag"])) for j in J.jobs("sc")]
    if not any(r for _, r in rows):
        return []
    e = J.SC_EARLY
    L = ["## Stochastic machines on flat CIFAR-10 (phase `sc`)", "",
         f"3-level colour thermometer, 45 000 / 5 000 / 10 000, seed 0, batch 128. Early stopping: patience {e['patience']} "
         f"epochs on the validation split (at least {e['min_epochs']}, at most {e['max_epochs']} epochs, {e['time_cap_h']:g} h). "
         "A stochastic arm (noise scale above 0) is selected on the validation accuracy of its expected machine, a control "
         "on its thresholded accuracy. Test accuracy in % at the selected epoch. One firing: every literal drawn anew for "
         "every clause and example; 8 firings: the class sums of 8 evaluations added; expected: the limit of many firings; "
         "frozen: the thresholded model (`w > 0`). Augmentation: random crop after padding 4 and horizontal flip.", ""]
    try:
        ref = json.loads((J.PROG / "results" / "reference.json").read_text())["cifar10_flat"]["tm"]
        L += ["TsetlinMachine in W&B `TM_CIFAR` (no augmentation, `results/reference.json`): " + ", ".join(
            f"{n} clauses per class {v['test_acc_at_best']:.2f} %" for n, v in sorted(ref.items(), key=lambda t: int(t[0]))) + ".", ""]
    except (FileNotFoundError, KeyError):
        pass
    L += ["| Clauses per class | Arm | Noise scale | Augmentation | One firing | 8 firings | Expected | Frozen | Validation (selection) | "
          "Best epoch | Epochs run | Stopped by | Frozen literals per clause | Hours |", "|" + "---|" * 14]
    for j, r in rows:
        if r is None:
            continue
        b = r["at_best"]
        f = lambda k, b=b: f"{b[k]:.2f}" if k in b else ""  # noqa: E731
        L.append(f"| {j['clauses']} | {j['arm']} | {j['gate_noise']:g} | {'yes' if j['aug'] else ''} | {f('test_fire1_acc')} | "
                 f"{f('test_fire8_acc')} | {f('test_expected_acc')} | {f('test_hard_acc')} | {b[r['select']]:.2f} | {b['epoch']} | "
                 f"{r['epochs_run']} | {r['stop']} | {b['mean_clause_len']:.1f} | {r['hours']:.1f} |")
    L.append(f"\n{sum(1 for _, r in rows if r)} of {len(rows)} runs done.")
    return L


def cv_tables():
    """Convolutional ste on Fashion-MNIST: the sweep (cv) and the comparison with ConvTsetlinMachine (cv2).
    Returns the lines and the cv choice (None until the sweep is complete)."""
    rows = [(j, rec(j["tag"])) for j in J.jobs("cv")]
    done = [(j, r) for j, r in rows if r is not None]
    if not done:
        return [], None
    L = ["## Convolutional ste on Fashion-MNIST: sweep (phase `cv`)", "",
         f"`ConvDiffTM`, 10x10 windows with position bits, {done[0][0]['clauses']} clauses per class, seed 0, "
         f"{done[0][0]['epochs']} epochs, 5 000 training images held out. Validation accuracy in % at the last epoch, best first. "
         "Hard = the thresholded model exported to `ConvTsetlinMachine` and evaluated by the library.", "",
         "| Learning rate | Sparsity penalty | OR substitute | Gate noise | Hard | Soft | Literals per clause | Empty | Dead | "
         "Train s/epoch |", "|" + "---|" * 10]
    for j, r in sorted(done, key=lambda t: -t[1]["hard_acc"]):
        orb = j["or_backward"] + (f" (tau {j['or_tau']:g})" if j["or_backward"] == "lse" else "")
        L.append(f"| {j['lr']:g} | {j['lam']:g} | {orb} | {j['gate_noise']:g} | {r['hard_acc']:.2f} | {r['soft_acc']:.2f} | "
                 f"{r['mean_clause_len']:.1f} | {r['frac_empty_clauses']:.2f} | {r['frac_dead_clauses']:.2f} | "
                 f"{r['train_s_per_epoch_mean']:.1f} |")
    L.append(f"\n{len(done)} of {len(rows)} runs done.")
    choice = None
    if len(done) == len(rows):
        j, r = max(done, key=lambda t: t[1]["hard_acc"])
        choice = dict(lr=j["lr"], lam=j["lam"], or_backward=j["or_backward"], or_tau=j["or_tau"], gate_noise=j["gate_noise"],
                      val_hard_acc=r["hard_acc"])
    g = defaultdict(list)
    for j in J.jobs("cv2"):
        r = rec(j["tag"])
        if r is not None:
            g[(j["clauses"], j["model"])].append(r)
    if g:
        L += ["", "## Convolutional ste against ConvTsetlinMachine, Fashion-MNIST (phase `cv2`)", "",
              "Test accuracy in % at the best validation epoch and at the last epoch, mean ± standard deviation (runs). "
              "Differentiable rows: the thresholded model. `ConvTsetlinMachine`: trained here on the same arrays and windows.", "",
              "| Clauses per class | Model | Test at best validation | Test at last epoch | Best validation | Best epoch | "
              "Literals per clause (best epoch) | Train s/epoch |", "|" + "---|" * 8]
        for (n, m), rs in sorted(g.items()):
            L.append(f"| {n} | {'ConvDiffTM ste' if m == 'diff' else 'ConvTsetlinMachine'} | "
                     f"{ms([r['test_hard_acc_at_best'] for r in rs])} | {ms([r['test_hard_acc'] for r in rs])} | "
                     f"{ms([r['best_val_hard_acc'] for r in rs])} | {ms([float(r['best_epoch']) for r in rs], 0)} | "
                     f"{ms([r['mean_clause_len_at_best'] for r in rs], 1)} | {ms([r['train_s_per_epoch_mean'] for r in rs], 1)} |")
        L.append(f"\n{sum(len(v) for v in g.values())} of {len(J.jobs('cv2'))} runs done.")
    return L, choice


def main():
    n = len(list(J.RESULTS.glob("*.json")))
    L = ["# Differentiable Tsetlin machine prototype", "",
         f"Generated by `python code/report.py` from `results/runs/*.json` ({n} records). Settings: `SETTINGS.md`.", "",
         "Hard = the thresholded model, exported with `to_tsetlin()` and evaluated by the library. Soft = the model as "
         "trained. Gap = soft minus hard. Accuracy in % at the last epoch, mean ± standard deviation (runs).", "",
         "## D1. Toy problems (test accuracy)", "",
         "| Data | Clause function | Hard | Soft | Gap (pp) | Literals per clause | Empty clauses | Dead clauses |", "|" + "---|" * 8]
    g = defaultdict(list)
    for j in J.jobs("d1"):
        r = rec(j["tag"])
        if r is not None and j["dataset"] != "mnist":
            g[(j["dataset"], j["clause"])].append(r)
    for ds in ("xor", "parity"):
        for fn in J.FUNCTIONS:
            rs = g.get((ds, fn), [])
            L.append(f"| {ds} | {fn} | {ms([r['hard_acc'] for r in rs])} | {ms([r['soft_acc'] for r in rs])} | "
                     f"{ms([r['gap'] for r in rs])} | {ms([r['mean_clause_len'] for r in rs], 1)} | "
                     f"{ms([r['frac_empty_clauses'] for r in rs])} | {ms([r['frac_dead_clauses'] for r in rs])} |")
    L += ["", "## D1. Flat MNIST sweep, 200 clauses per class, seed 0 (validation accuracy; best setting per function)", "",
          f"Standard machine at the same size in `experiments/fuzzy_tm`: {J.MNIST_REFERENCE} % (test, untuned).", "",
          "| Clause function | Runs done | Best hard | Its soft | Gap (pp) | Learning rate | Temperature | Sparsity penalty | "
          "Literals per clause | Empty | Dead | Best soft of any setting |", "|" + "---|" * 12]
    settings = []
    for fn, lf in J.variants():
        rs = [(j, rec(j["tag"])) for j in J.jobs("d1") if j["dataset"] == "mnist" and j["clause"] == fn and j["LF"] == lf]
        done = [(j, r) for j, r in rs if r is not None]
        if not done:
            L.append(f"| {name(fn, lf)} | 0 of {len(rs)} | | | | | | | | | | |")
            continue
        j, r = max(done, key=lambda t: t[1]["hard_acc"])
        L.append(f"| {name(fn, lf)} | {len(done)} of {len(rs)} | {r['hard_acc']:.2f} | {r['soft_acc']:.2f} | {r['gap']:+.2f} | "
                 f"{j['lr']:g} | {j['t']:g} | {j['lam']:g} | {r['mean_clause_len']:.1f} | {r['frac_empty_clauses']:.2f} | "
                 f"{r['frac_dead_clauses']:.2f} | {max(x['soft_acc'] for _, x in done):.2f} |")
        if len(done) == len(rs):
            settings.append(dict(clause=fn, LF=lf, lr=j["lr"], t=j["t"], lam=j["lam"], val_hard_acc=r["hard_acc"]))
    L += ["", "## D1b. Flat MNIST, full training set, the chosen setting (test accuracy)", "",
          "| Clause function | Hard | Soft | Gap (pp) | Literals per clause | Exported as | Train s/epoch |", "|" + "---|" * 7]
    g = defaultdict(list)
    for j in J.jobs("d1b"):
        r = rec(j["tag"])
        if r is not None:
            g[(j["clause"], j["LF"])].append(r)
    for (fn, lf), rs in g.items():
        L.append(f"| {name(fn, lf)} | {ms([r['hard_acc'] for r in rs])} | {ms([r['soft_acc'] for r in rs])} | "
                 f"{ms([r['gap'] for r in rs])} | {ms([r['mean_clause_len'] for r in rs], 1)} | {rs[0]['hp']['exported_class']} | "
                 f"{ms([r['train_s_per_epoch_mean'] for r in rs], 1)} |")
    if not g:
        L.append("| | | | | | | not run |")
    L += [""] + d2_tables()
    L += [""] + ab_tables()
    L += [""] + sc_tables()
    cvl, cv_choice = cv_tables()
    L += [""] + cvl
    (J.PROG / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"REPORT.md written from {n} records")
    if "--choose-cv" in sys.argv:
        if cv_choice is None:
            sys.exit("the cv sweep is not complete: no choice written")
        J.CHOICE_CV.write_text(json.dumps(dict(source="cv", setting=cv_choice), indent=1) + "\n")
        print("choice for cv2:", cv_choice)
    if "--choose" in sys.argv:
        if len(settings) < len(J.variants()):
            sys.exit(f"the MNIST sweep is not complete ({len(settings)} of {len(J.variants())} functions): no choice written")
        J.CHOICE.write_text(json.dumps(dict(source="d1", settings=settings), indent=1) + "\n")
        print("choice for d1b:", settings)


if __name__ == "__main__":
    main()
