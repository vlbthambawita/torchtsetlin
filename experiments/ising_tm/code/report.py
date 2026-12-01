"""REPORT.md from results/runs/*.json: ``python code/report.py``."""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ijobs as J  # noqa: E402

NAMES = {"A": "Path A: automata, coupling step between updates (`TsetlinMachine`)",
         "B": "Path B: backpropagation, coupling energy in the loss (`DiffTM`, straight-through clause)"}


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


def div_tables():
    """The diversity follow-up (phase div): mean ± standard deviation over the seeds."""
    js = J.jobs("div")
    g = defaultdict(list)
    for j in js:
        r = rec(j["tag"])
        if r is not None:
            g[(j["path"], j["dataset"], j["kind"], j["strength"], j.get("T"), j.get("s"), j.get("budget"), j.get("lam"))].append(r)
    if not g:
        return []
    n_done = sum(len(v) for v in g.values())
    cols = lambda rs: (f"{ms([r['val_acc'] for r in rs])} | {ms([r['test_acc_at_best'] for r in rs])} | {ms([r['train_acc_running'] for r in rs])} | "  # noqa: E731
                       f"{ms([r['mean_clause_len'] for r in rs], 1)} | {ms([r['mean_jaccard'] for r in rs], 3)}")
    L = ["# Diversity follow-up (phase `div`)", "",
         f"{n_done} of {len(js)} runs. Does the diversity coupling do more than a regulariser that shortens clauses? 30 epochs, "
         "mean ± standard deviation over the seeds (runs). Validation at the last epoch; test at the epoch with the best "
         "validation accuracy. Overlap: mean Jaccard overlap of two clauses of the same class and polarity.", "",
         "## Path A, MNIST, 200 clauses per class: the same T x s grid without and with the coupling (strength 0.1)", "",
         "| T | s | Coupling | Validation | Test at best validation | Train | Literals per clause | Overlap |", "|" + "---|" * 8]
    for T in J.DIV_T:
        for sp in J.DIV_S:
            for kind, j in (("none", 0.0), ("diversity", 0.1)):
                rs = g.get(("A", "mnist", kind, j, T, sp, None, None), [])
                if rs:
                    L.append(f"| {T} | {sp:g} | {'none' if kind == 'none' else 'diversity'} | {cols(rs)} |")
    best = {}
    for kind, j in (("none", 0.0), ("diversity", 0.1)):
        cand = [(st.mean(r["val_acc"] for r in rs), k, rs) for k, rs in g.items()
                if k[:4] == ("A", "mnist", kind, j) and k[6] is None and len(rs) == len(J.DIV_SEEDS)]
        if cand:
            best[kind] = max(cand, key=lambda t: t[0])
    if len(best) == 2:
        L += ["", "Best grid point of each by mean validation accuracy (the same tuning budget): " + "; ".join(
            f"{'uncoupled' if k == 'none' else 'diversity'} T {v[1][4]}, s {v[1][5]:g}: validation {ms([r['val_acc'] for r in v[2]])}, "
            f"test {ms([r['test_acc_at_best'] for r in v[2]])}, {ms([r['mean_clause_len'] for r in v[2]], 1)} literals per clause"
            for k, v in best.items()) + "."]
    L += ["", "## Path A, MNIST at T 25, s 10: the coupling against a literal budget", "",
          "| Model | Validation | Test at best validation | Train | Literals per clause | Overlap |", "|" + "---|" * 6]
    rows = [("uncoupled", ("A", "mnist", "none", 0.0, 25, 10.0, None, None))]
    rows += [(f"uncoupled, literal budget {b}", ("A", "mnist", "none", 0.0, 25, 10.0, b, None)) for b in J.DIV_BUDGET]
    rows += [(f"diversity {j:g}", ("A", "mnist", "diversity", j, 25, 10.0, None, None)) for j in (0.1, 1.0)]
    L += [f"| {name} | {cols(g[k])} |" for name, k in rows if g.get(k)]
    L += ["", "## Path A, Fashion-MNIST, 200 clauses per class (T 25, s 10)", "",
          "| Model | Validation | Test at best validation | Train | Literals per clause | Overlap |", "|" + "---|" * 6]
    rows = [("uncoupled", ("A", "fmnist", "none", 0.0, 25, 10.0, None, None))]
    rows += [(f"diversity {j:g}", ("A", "fmnist", "diversity", j, 25, 10.0, None, None)) for j in (0.01, 0.1)]
    L += [f"| {name} | {cols(g[k])} |" for name, k in rows if g.get(k)]
    for ds in ("mnist", "fmnist", "cifar10"):
        rows = [(f"uncoupled, sparsity penalty {lam:g}", ("B", ds, "none", 0.0, None, None, None, lam)) for lam in (1e-4,) + J.DIV_LAM]
        rows += [(f"diversity {j:g} (penalty 0.0001)", ("B", ds, "diversity", j, None, None, None, 1e-4)) for j in J.DIV_J]
        rows = [(name, g[k]) for name, k in rows if g.get(k)]
        if rows:
            L += ["", f"## Path B, {ds}, {J.DIFF[ds]['clauses']} clauses per class: the coupling against the sparsity penalty, by clause length", "",
                  "| Model | Validation | Test at best validation | Train | Literals per clause | Overlap |", "|" + "---|" * 6]
            L += [f"| {name} | {cols(rs)} |" for name, rs in sorted(rows, key=lambda t: -st.mean(r["mean_clause_len"] for r in t[1]))]
    return L + [""]


def main():
    js = J.jobs("pilot")
    done = [(j, rec(j["tag"])) for j in js]
    L = ["# Ising-coupled Tsetlin machine clauses: first try", "",
         f"Generated by `python code/report.py` from `results/runs/*.json` ({sum(1 for _, r in done if r)} of {len(js)} runs of "
         "phase `pilot`). Plan (private repository): `torchtsetlin_plans/experiments/Ising_TM/PLAN.md`.", "",
         "Flat inputs, seed 0, 30 epochs, one run per row, settings not tuned: this phase asks whether the couplings do "
         "anything, it decides no claim. Accuracy in % of ordinary clauses (Path A: the automata; Path B: the thresholded "
         "export): validation at the last epoch, and test at the epoch with the best validation accuracy. Change = "
         "validation accuracy minus the uncoupled row. Strength: Path A, the probability per batch that an automaton "
         "with field 1 moves one state; Path B, the weight of the energy term. Coherence: share of included literals with "
         "an included spatial neighbour (in brackets: the same on a shuffled image, the value expected by chance for clauses "
         "of this size). Overlap: mean Jaccard overlap of two clauses of the same class and polarity.", ""]
    for ds in ("mnist", "fmnist", "cifar10"):
        for path in ("A", "B"):
            rows = [(j, r) for j, r in done if j["dataset"] == ds and j["path"] == path and r]
            if not rows:
                continue
            c = rows[0][0]["clauses"]
            L += [f"## {ds}, {c} clauses per class. {NAMES[path]}", "",
                  "| Coupling | Strength | Validation | Change (pp) | Test at best validation | Train | Literals per clause | Coherence | "
                  "Contradictory clauses | Overlap | Empty clauses | s/epoch |", "|" + "---|" * 12]
            base = next((r["val_acc"] for j, r in rows if j["kind"] == "none"), None)
            for j, r in rows:
                name = "none" if j["kind"] == "none" else j["kind"] + (", shuffled neighbourhood" if j["shuffled"] else "")
                diff = "" if j["kind"] == "none" or base is None else f"{r['val_acc'] - base:+.2f}"
                L.append(f"| {name} | {j['strength']:g} | {r['val_acc']:.2f} | {diff} | {r['test_acc_at_best']:.2f} | {r['train_acc_running']:.2f} | "
                         f"{r['mean_clause_len']:.1f} | {r['coherence']:.3f} ({r['coherence_shuffled']:.3f}) | {r['frac_contradictory_clauses']:.3f} | "
                         f"{r.get('mean_jaccard', float('nan')):.3f} | {r['frac_empty_clauses']:.2f} | {r['train_s_per_epoch_mean']:.1f} |")
            L.append("")
    L += div_tables()
    (J.PROG / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"REPORT.md written ({sum(1 for _, r in done if r)} of {len(js)} runs)")


if __name__ == "__main__":
    main()
