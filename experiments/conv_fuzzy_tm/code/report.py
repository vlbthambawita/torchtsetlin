"""REPORT.md from results/runs/*.json; ``--choose`` also writes results/choice.json (the e1 setting
with the best mean validation accuracy over MNIST and Fashion-MNIST) that e2 then uses."""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobs as J  # noqa: E402

NAMES = {"mnist": "MNIST", "fmnist": "Fashion-MNIST", "cifar10": "CIFAR-10"}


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


def e1_tables():
    rule, sweep = defaultdict(list), {}
    for j in J.jobs("e1"):
        r = rec(j["tag"])
        if r is None:
            continue
        base = (j["s"], j["LF"], j["L"]) == (J.BASE["s"], J.BASE["LF"], J.BASE["L"])
        if base:
            rule[(j["dataset"], j["clauses"], j["rule"])].append(r["val_acc_last"])
        if j["clauses"] == 200 and j["rule"] == "uniform" and j["seed"] == 0:
            sweep[(j["dataset"], j["s"], j["LF"], j["L"])] = r["val_acc_last"]
    L = ["## E1. Patch rule (validation accuracy % at the last epoch, mean ± standard deviation (runs))", "",
         "| Data | Clauses per class | " + " | ".join(J.RULES) + " |", "|---|---|" + "---|" * len(J.RULES)]
    for ds in J.IMG:
        for c in (20, 200):
            L.append(f"| {NAMES[ds]} | {c} | " + " | ".join(ms(rule.get((ds, c, r_), [])) for r_ in J.RULES) + " |")
    L += ["", "## E1. Sweep at 200 clauses per class, rule `uniform`, seed 0 (validation accuracy %)", "",
          "| s | Tolerance (LF) | Literal limit | " + " | ".join(NAMES[d] for d in J.IMG) + " | Mean |", "|---|---|---|" + "---|" * (len(J.IMG) + 1)]
    best = None
    for s in J.SWEEP_S:
        for lf, lim in J.SWEEP_LF_L:
            v = [sweep.get((ds, s, lf, lim)) for ds in J.IMG]
            mean = st.mean(v) if all(x is not None for x in v) else None
            L.append(f"| {s:g} | {lf} | {lim} | " + " | ".join("" if x is None else f"{x:.2f}" for x in v) + f" | {'' if mean is None else f'{mean:.2f}'} |")
            if mean is not None and (best is None or mean > best[0]):
                best = (mean, s, lf, lim)
    rules = {r_: [st.mean(rule[(ds, c, r_)]) for ds in J.IMG for c in (20, 200) if rule.get((ds, c, r_))] for r_ in J.RULES}
    return L + [""], best, {k: st.mean(v) for k, v in rules.items() if len(v) == 4}


def e2_table():
    L = ["## E2. Against ConvTsetlinMachine (test accuracy %)", "",
         "MNIST and Fashion-MNIST: the last of 30 epochs, mean ± standard deviation (runs). CIFAR-10: at the "
         "best-validation epoch, seed 0.", "",
         "| Data | Clauses per class | Fuzzy | ConvTM | Difference (pp) | Fuzzy literals per clause | ConvTM literals per clause | "
         "Fuzzy train s/epoch | ConvTM train s/epoch |", "|" + "---|" * 9]
    g = defaultdict(list)
    for j in J.jobs("e2"):
        r = rec(j["tag"])
        if r is not None:
            g[(j["dataset"], j["clauses"], j["model"])].append(r)
    key = lambda ds: "test_acc_at_best" if ds == "cifar10" else "test_acc_last"  # noqa: E731
    for ds, cs in (("mnist", (20, 200, 2000)), ("fmnist", (20, 200, 2000)), ("cifar10", (200, 2000, 8000))):
        for c in cs:
            f, o = g.get((ds, c, "fuzzy"), []), g.get((ds, c, "conv"), [])
            fa, oa = [r[key(ds)] for r in f], [r[key(ds)] for r in o]
            diff = f"{st.mean(fa) - st.mean(oa):+.2f}" if fa and oa else ""
            L.append(f"| {NAMES[ds]} | {c} | {ms(fa)} | {ms(oa)} | {diff} | {ms([r['mean_clause_len'] for r in f], 1)} | "
                     f"{ms([r['mean_clause_len'] for r in o], 1)} | {ms([r['train_s_per_epoch_mean'] for r in f], 1)} | "
                     f"{ms([r['train_s_per_epoch_mean'] for r in o], 1)} |")
    return L + ["", "Epoch times are not timings when runners share a GPU.", ""]


def reference():
    try:
        return json.loads((J.PROG / "results" / "reference_wandb.json").read_text())
    except FileNotFoundError:
        return None


def cifar_tables():
    L = ["## C1. CIFAR-10 settings screen (2 000 clauses per class, seed 0)", "",
         "| Arm | Best validation % | Test % at that epoch | Test % last | Epochs (best) | Literals per clause | Train s/epoch | Status |",
         "|" + "---|" * 8]
    best = None
    for j in J.jobs("c1"):
        r = rec(j["tag"])
        if r is None:
            L.append(f"| {j['arm']} | | | | | | | not finished |")
            continue
        L.append(f"| {j['arm']} | {r['best_val_acc']:.2f} | {r['test_acc_at_best']:.2f} | {r['test_acc_last']:.2f} | "
                 f"{r['epochs_run']} ({r['best_epoch']}) | {r['mean_clause_len']:.1f} | {r['train_s_per_epoch_mean']:.0f} | {r['stop_reason']} |")
        if best is None or r["best_val_acc"] > best[0]:
            best = (r["best_val_acc"], j)
    ref = reference()
    L += ["", "## C2. CIFAR-10, long runs with the chosen arm (seed 0)", ""]
    if ref:
        L += [f"ConvTsetlinMachine in W&B `TM_CIFAR` at batch 32 (`results/reference_wandb.json`, fetched {ref['fetched']}): "
              + ", ".join(f"{c} clauses per class {v['test_acc_at_best']:.2f} % (`{v['name']}`)" for c, v in ref["best"].items()) + ".", ""]
    L += ["| Clauses per class | Clause dropout | Test % at best validation | Best validation % | Test % last | Epochs (best) | "
          "ConvTM reference % | Difference (pp) | Train s/epoch | Peak GPU GiB | Status |", "|" + "---|" * 11]
    for j in J.jobs("c2"):
        r = rec(j["tag"])
        refv = ref["best"].get(str(j["clauses"]), {}).get("test_acc_at_best") if ref else None
        if r is None:
            L.append(f"| {j['clauses']} | {j['drop']:g} | | | | | {'' if refv is None else f'{refv:.2f}'} | | | | not finished |")
            continue
        acc = r["test_acc_at_best"]
        L.append(f"| {j['clauses']} | {j['drop']:g} | {acc:.2f} | {r['best_val_acc']:.2f} | {r['test_acc_last']:.2f} | "
                 f"{r['epochs_run']} ({r['best_epoch']}) | {'' if refv is None else f'{refv:.2f}'} | "
                 f"{'' if refv is None else f'{acc - refv:+.2f}'} | "
                 f"{r['train_s_per_epoch_mean']:.0f} | {r['peak_gpu_mib'] / 1024:.1f} | {r['stop_reason']} |")
    if not J.jobs("c2"):
        L.append("| | | | | | | | | | | the c1 arm is not chosen yet |")
    return L + [""], best


def price_table():
    L = ["## Cost (pricing runs: 40 timed updates, not results)", "",
         "| Run | ms per update | Train s per epoch | Evaluation s per epoch | Peak GPU GiB | GPU |", "|---|---|---|---|---|---|"]
    for j in J.jobs("price"):
        r = rec(j["tag"])
        if r is not None:
            L.append(f"| `{j['tag']}` | {1000 * r['s_per_update']:.0f} | {r['train_s_per_epoch']:.0f} | {r['eval_s_per_epoch']:.0f} | "
                     f"{r['peak_gpu_gib']:.1f} | {r['env']['gpu']} |")
    return L + [""]


def main():
    t1, best, rules = e1_tables()
    n = len(list(J.RESULTS.glob("*.json")))
    L = ["# Convolutional fuzzy Tsetlin machine: prototype against ConvTsetlinMachine (GitHub #30)", "",
         f"Generated by `python code/report.py` from `results/runs/*.json` ({n} records). Settings: `SETTINGS.md`.", ""]
    tc, best_c1 = cifar_tables()
    L += t1 + e2_table() + tc + price_table()
    (J.PROG / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"REPORT.md written from {n} records")
    if "--choose-cifar" in sys.argv:
        done = [j for j in J.jobs("c1") if rec(j["tag"]) is not None]
        if best_c1 is None or len(done) < len(J.jobs("c1")):
            sys.exit(f"c1 is not complete ({len(done)} of {len(J.jobs('c1'))} runs): no choice written")
        j = best_c1[1]
        ch = dict(arm=j["arm"], rule=j["rule"], s=j["s"], LF=j["LF"], L=j["L"], T_mult=j["T_mult"], weights=j["weights"],
                  negatives=j["negatives"], drop=j["drop"], aug=j["aug"], best_val_acc=best_c1[0], source="c1")
        J.CHOICE_CIFAR.write_text(json.dumps(ch, indent=1) + "\n")
        print("choice for c2:", ch)
    if "--choose" in sys.argv:
        if best is None or len(rules) < len(J.RULES):
            sys.exit("e1 is not complete: no choice written")
        # the patch rule: the best mean; "uniform" unless another one is ahead by more than 0.2 pp
        top = max(rules, key=rules.get)
        rule = top if rules[top] - rules["uniform"] > 0.2 else "uniform"
        ch = dict(rule=rule, s=best[1], LF=best[2], L=best[3], source="e1",
                  sweep_mean_val_acc=best[0], rule_mean_val_acc=rules)
        J.CHOICE.write_text(json.dumps(ch, indent=1) + "\n")
        print("choice for e2:", ch)


if __name__ == "__main__":
    main()
