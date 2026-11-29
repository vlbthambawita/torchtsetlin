"""REPORT.md from the result records. Nothing in the report is typed by hand.

    python code/report.py            # results/runs/*.json -> REPORT.md
    python code/report.py --smoke    # results/smoke/*.json -> printed (seconds, not results)
"""
import json
import statistics
import sys
from collections import defaultdict

from common import HERE, RESULTS
from jobs import jobs

README = dict(acc=0.98, epochs=1000, train_total_s=5.0, predictions_per_s=38e6)   # Tsetlin.jl README, MNIST


def load(folder):
    return {p.stem: json.loads(p.read_text()) for p in sorted((RESULTS / folder).glob("*.json"))}


def ms(vals, pct=True, digits=2):
    if not vals:
        return "–"
    k = 100 if pct else 1
    m = statistics.mean(vals) * k
    if len(vals) == 1:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {statistics.stdev(vals) * k:.{digits}f}"


def groups(recs, phase):
    """(dataset, clauses per class, row label) -> records of that cell, over the seeds."""
    g = defaultdict(list)
    for j in jobs(phase):
        r = recs.get(j["name"])
        if r is not None:
            g[(j["dataset"], j["params"].get("clauses"), j["row"])].append(r)
    return g


def cells(rs):
    n = len(rs)
    return [ms([r["final"]["acc"] for r in rs]), ms([r["final"]["f1"] for r in rs]),
            ms([r["best_acc"] for r in rs]), ms([r["literals_per_clause"] for r in rs], pct=False, digits=1),
            ms([r["train_s_median"] for r in rs], pct=False), str(n)]


HEAD = "| Dataset | Clauses per class | Row | Accuracy % (final) | F1 % | Best epoch % (log only) | Literals per clause | Train s/epoch | Runs |"


def table(recs, phase):
    g = groups(recs, phase)
    if not g:
        return ["No records yet.", ""]
    L = [HEAD, "|" + "---|" * 9]
    for (ds, n, row), rs in g.items():
        L.append(f"| {ds} | {n} | {row} | " + " | ".join(cells(rs)) + " |")
    return L + [""]


def e1(recs):
    L = ["| Run | Final accuracy % | Best % | Training, all epochs (s) | Predictions per second | Threads |", "|---|---|---|---|---|---|",
         f"| README | {README['acc'] * 100:.0f} | | about {README['train_total_s']:.0f} | {README['predictions_per_s']:.2e} | not given |"]
    for j in jobs("e1"):
        r = recs.get(j["name"])
        if r:
            L.append(f"| {j['row']} | {r.get('final_acc', 0) * 100:.2f} | {r.get('best_acc', 0) * 100:.2f} | "
                     f"{r.get('train_s_total', float('nan')):.1f} | {float(r.get('predictions_per_s', 'nan')):.2e} | {r.get('threads', '')} |")
    return L + [""]


def e2(recs):
    g = groups(recs, "e2")
    L = ["| Dataset | Clauses per class | Prototype acc % | Tsetlin.jl acc % | Difference (pp) | Prototype literals | Tsetlin.jl literals | Agree |", "|" + "---|" * 8]
    for (ds, n) in sorted({k[:2] for k in g}):
        a = [r for k, rs in g.items() if k[:2] == (ds, n) and k[2].startswith("prototype") for r in rs]
        b = [r for k, rs in g.items() if k[:2] == (ds, n) and k[2].startswith("Tsetlin.jl") for r in rs]
        if not a or not b:
            continue
        xa, xb = [r["final"]["acc"] for r in a], [r["final"]["acc"] for r in b]
        diff = (statistics.mean(xa) - statistics.mean(xb)) * 100
        spread = (statistics.pstdev(xa) + statistics.pstdev(xb)) * 100
        ok = "yes" if abs(diff) <= max(spread, 0.5) else "NO"
        L.append(f"| {ds} | {n} | {ms(xa)} | {ms(xb)} | {diff:+.2f} | {ms([r['literals_per_clause'] for r in a], False, 1)} | "
                 f"{ms([r['literals_per_clause'] for r in b], False, 1)} | {ok} |")
    return L + ["", "Agree: the difference of the mean accuracies is at most the sum of the two seed spreads, or 0.5 pp.", ""]


def deltas(recs, phase, base_row, key):
    """Rows of `phase` against the native sequential prototype of the same dataset and clause count."""
    g = groups(recs, phase)
    L = [f"| Dataset | Clauses per class | {key} | Accuracy % | Change (pp) | Literals per clause | Runs |", "|" + "---|" * 7]
    for (ds, n, row), rs in g.items():
        base = g.get((ds, n, base_row))
        acc = [r["final"]["acc"] for r in rs]
        ch = "" if not base or row == base_row else f"{(statistics.mean(acc) - statistics.mean(r['final']['acc'] for r in base)) * 100:+.2f}"
        L.append(f"| {ds} | {n} | {row} | {ms(acc)} | {ch} | {ms([r['literals_per_clause'] for r in rs], False, 1)} | {len(rs)} |")
    return L + [""] if g else ["No records yet.", ""]


def e6(recs):
    L = ["| Implementation | Clauses per class | Device | Train s/epoch | Test set prediction (s) | Predictions per second | Compile (s) |", "|" + "---|" * 7]
    found = False
    for j in jobs("e6"):
        r = recs.get(j["name"])
        if not r:
            continue
        found = True
        dev = f"CPU, {r.get('julia_threads') or j.get('threads')} threads" if r["device"] == "cpu" else r["env"].get("gpu", r["device"])
        rows = [(j["row"], r["test_s_median"])]
        if "predict_compiled_s" in r:
            rows = [(j["row"] + " (plain)", statistics.median(r["predict_plain_s"])),
                    (j["row"] + " (compiled)", statistics.median(r["predict_compiled_s"]))]
        for label, t in rows:
            L.append(f"| {label} | {j['params']['clauses']} | {dev} | {r['train_s_median']:.3f} | {t:.4f} | "
                     f"{r['n_test'] / t:.3e} | {r.get('compile_s', float('nan')):.1f} |")
    return L + [""] if found else ["No records yet.", ""]


def sweep(recs):
    js = [j for j in jobs("sweep") if j["name"] in recs]
    if not js:
        return ["No records yet.", ""]
    rows = list(dict.fromkeys(j["row"] for j in js))
    ns = sorted({j["params"]["clauses"] for j in js})
    get = {(j["row"], j["params"]["clauses"]): recs[j["name"]] for j in js}
    out = []
    for title, f in (("Training: examples per second", lambda r: r["n_train"] / r["train_s_median"]),
                     ("Prediction: examples per second", lambda r: r["n_test"] / (statistics.median(r["predict_compiled_s"]) if "predict_compiled_s" in r else r["test_s_median"])),
                     ("Accuracy % after the timed epochs (10 000 training examples; not a result)", lambda r: 100 * r["final"]["acc"])):
        out += [f"**{title}**", "", "| Clauses per class | " + " | ".join(rows) + " |", "|" + "---|" * (len(rows) + 1)]
        for n in ns:
            out.append(f"| {n} | " + " | ".join((f"{f(get[(r, n)]):,.0f}" if "Accuracy" not in title else f"{f(get[(r, n)]):.1f}") if (r, n) in get else "–" for r in rows) + " |")
        out.append("")
    return out


def smoke():
    recs = load("smoke")
    print(f"{'job':28} {'impl':6} {'acc':>7} {'train s/epoch':>14} {'test s':>8} {'lits/clause':>12}")
    for name, r in recs.items():
        print(f"{name:28} {r['job']['impl']:6} {r['final']['acc']:7.4f} {r['train_s_median']:14.3f} "
              f"{r['test_s_median']:8.3f} {r['literals_per_clause']:12.1f}")
    print("Smoke runs use small subsets and few epochs: they show that the pipeline works, nothing else.")


def e8(recs):
    """Library model against the prototype's record of the same dataset, clause count and batch."""
    L, n = ["| Dataset | Clauses per class | Update | Library acc % | Prototype acc % | Difference (pp) | "
            "Library literals | Prototype literals | Library train s/epoch | Within 0.5 pp |", "|" + "---|" * 10], 0
    for j in jobs("e8"):
        r = recs.get(j["name"])
        if r is None:
            continue
        n += 1
        c, mode = j["params"]["clauses"], "seq" if j["batch"] == 1 else f"b{j['batch']}"
        p = recs.get(f"proto_{j['dataset']}_c{c}_{mode}_s{j['seed']}")
        a = 100 * r["final"]["acc"]
        row = f"| {j['dataset']} | {c} | {'sequential' if j['batch'] == 1 else 'batch ' + str(j['batch'])} | {a:.2f} | "
        if p is None:
            row += f"– | – | {r['literals_per_clause']:.1f} | – | {r['train_s_median']:.2f} | – |"
        else:
            d = a - 100 * p["final"]["acc"]
            row += (f"{100 * p['final']['acc']:.2f} | {d:+.2f} | {r['literals_per_clause']:.1f} | "
                    f"{p['literals_per_clause']:.1f} | {r['train_s_median']:.2f} | {'yes' if abs(d) <= 0.5 else 'NO'} |")
        L.append(row)
    return (L if n else ["No records yet."]) + [""]


def main():
    if "--smoke" in sys.argv:
        return smoke()
    recs = load("runs")
    env = next(iter(recs.values()))["env"] if recs else {}
    L = ["# Fuzzy-Pattern Tsetlin machine: prototype against Tsetlin.jl and the standard machine", "",
         "Generated by `python code/report.py` from `results/runs/*.json`. Settings: `SETTINGS.md`.", "",
         f"Records: {len(recs)}. " + (f"CPU: {env.get('cpu')}. torchtsetlin {env.get('torchtsetlin')}, "
                                      f"Julia {env.get('julia')}, Tsetlin.jl `{(env.get('tsetlin_jl_commit') or '')[:7]}`." if env else ""), "",
         "All accuracies are from the last epoch (mean ± standard deviation over the seeds).", "",
         "## E1. Reproduction of Tsetlin.jl's MNIST example", ""] + e1(recs)
    L += ["## E2. Same algorithm, two implementations", ""] + e2(recs)
    L += ["## E3. Against the standard machine", ""] + table(recs, "e3")
    L += ["## E4. Ablation: one option changed from the native setting", ""] + deltas(recs, "e4", "prototype native", "Option")
    L += ["## E5. Batch updates against sequential", ""] + deltas(recs, "e5", "prototype native", "Update")
    L += ["## E6. Speed (reference only; the prototype is not timed here)", ""] + e6(recs)
    L += ["## Speed against the clause count (MNIST subset, timing only)", ""] + sweep(recs)
    L += ["## E8. The library model (`tt.FuzzyTsetlinMachine`, issue #29) against the prototype", "",
          "Same setting, same update mode, seed 0 on both sides (the random streams differ).", ""] + e8(recs)
    (HERE / "REPORT.md").write_text("\n".join(L))
    print(f"REPORT.md written from {len(recs)} records")


if __name__ == "__main__":
    main()
