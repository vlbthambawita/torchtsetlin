"""The job list of every phase. Every setting of the programme is in this file.

    python code/jobs.py              # the settings table (SETTINGS.md is this output)
    python code/jobs.py e3           # the job names of one phase

A job is a dict: name, impl ("proto" | "jl" | "tt" | "jl_example"), dataset, seed, epochs and the
parameters of the implementation. Names do not contain the phase: a run that two phases need is
done once. Values marked "proposal" have no source in Tsetlin.jl or in the paper harness; they are
to be confirmed at the E0 gate.
"""
import sys

SEEDS = (0,)                                                         # user, 2026-11-27: seed 0 only
EPOCHS = dict(xor=100, bc=100, mnist=100, fmnist=100, imdb=30, cifar10=50)   # proposal
SPEED_EPOCHS = 3                 # timed epochs of a speed job (median reported)
THREADS = (1, 4, 10, 32)         # 32 = all threads of the Ryzen 9 3950X
BATCHES = (10, 50, 200, 1000)    # E5; batch 1 is the sequential row
CLAUSES = (20, 200, 2000)        # clauses per class of the clause curve

# FPTM settings: clauses per class, T, S, L, LF, include limit (of 256 states), source
FPTM = {
    ("mnist", 20): (16, 800, 150, 75, 128, "examples/MNIST/mnist.jl (shipped)"),
    ("mnist", 200): (28, 200, 16, 8, 128, "examples/MNIST/mnist.jl (alternative in the file)"),
    ("mnist", 2000): (64, 400, 12, 4, 128, "examples/MNIST/mnist.jl (alternative in the file)"),
    ("fmnist", 20): (16, 800, 150, 75, 128, "examples/MNIST/mnist.jl (DATASET switch)"),
    ("fmnist", 200): (28, 200, 16, 8, 128, "as MNIST"),
    ("fmnist", 2000): (64, 400, 12, 4, 128, "as MNIST"),
    ("imdb", 20): (32, 2000, 100, 10, 240, "proposal: imdb_optimal.jl with 20 clauses"),
    ("imdb", 200): (32, 2000, 100, 10, 240, "examples/IMDb/imdb_optimal.jl"),
    ("imdb", 2000): (32, 2000, 100, 10, 240, "proposal: imdb_optimal.jl with 2000 clauses"),
    ("xor", 20): (16, 12, 8, 4, 220, "proposal: examples/NoisyParity (128 clauses there)"),
    ("xor", 200): (16, 12, 8, 4, 220, "proposal"),
    ("xor", 2000): (16, 12, 8, 4, 220, "proposal"),
    ("bc", 20): (16, 200, 32, 8, 240, "proposal"),
    ("bc", 200): (28, 200, 16, 8, 240, "proposal"),
    ("bc", 2000): (64, 400, 12, 4, 240, "proposal"),
    ("cifar10", 20): (16, 800, 150, 75, 240, "proposal: MNIST settings"),
    ("cifar10", 200): (28, 200, 16, 8, 240, "proposal: MNIST settings"),
    ("cifar10", 2000): (64, 400, 12, 4, 240, "proposal: MNIST settings"),
}
NATIVE = dict(mnist=20, fmnist=20, imdb=200, xor=20, bc=20, cifar10=200)   # the "native" clause count

# Standard torchtsetlin machine, best known setting: clauses per class, T, s, boost, weighted, source
TT_BEST = {
    "xor": (10, 15, 3.9, False, False, "paper_experiments B1"),
    "bc": (800, 40, 5.0, True, False, "paper_experiments B3"),
    "mnist": (2000, 50, 10.0, True, False, "paper_experiments B4"),
    "fmnist": (2000, 50, 10.0, True, False, "proposal: B4's setting"),
    "imdb": (10000, 8000, 10.0, True, True, "paper_experiments B9"),
    "cifar10": (2000, 50, 10.0, True, False, "proposal: B4's setting"),
}
# Standard machine at the clause counts of the curve: T, s (boost on, unweighted). proposal
TT_CURVE = {20: (10, 10.0), 200: (25, 10.0), 2000: (50, 10.0)}
TT_BATCH = 50                    # batch update; 10-50 matches sequential on Noisy XOR (docs/benchmarks.md)

DATASETS = ("xor", "bc", "mnist", "fmnist", "imdb", "cifar10")
ABLATION_DATASETS = ("mnist", "fmnist", "imdb")
BATCH_DATASETS = ("mnist", "fmnist")


def fptm_params(dataset, n):
    T, S, L, LF, limit, _ = FPTM[(dataset, n)]
    return dict(clauses=n, T=T, s=S, L=L, LF=LF, n_states=256, include_limit=limit)


def proto(dataset, n, seed, batch=1, tag="", epochs=None, **options):
    p = dict(fptm_params(dataset, n), **options)
    mode = "seq" if batch == 1 else f"b{batch}"
    name = f"proto_{dataset}_c{n}_{mode}{'_' + tag if tag else ''}_s{seed}"
    return dict(name=name, impl="proto", dataset=dataset, seed=seed, batch=batch, params=p,
                epochs=epochs or EPOCHS[dataset], row=f"prototype {tag or 'native'}"
                + ("" if batch == 1 else f", batch {batch}"))


def jl(dataset, n, seed, threads=1, tag="", epochs=None, **override):
    p = dict(fptm_params(dataset, n), **override)
    name = f"jl_{dataset}_c{n}_t{threads}{'_' + tag if tag else ''}_s{seed}"
    return dict(name=name, impl="jl", dataset=dataset, seed=seed, threads=threads, params=p,
                epochs=epochs or EPOCHS[dataset], shuffle=True, index=False, reps=3,
                row=f"Tsetlin.jl {tag or 'native'}" + ("" if threads == 1 else f", {threads} threads"))


def tt(dataset, seed, n=None, device="cuda", threads=None, tag="", epochs=None):
    if n is None:
        n, T, s, boost, weighted, _ = TT_BEST[dataset]
        label, row = "best", "torchtsetlin standard, best known"
    else:
        (T, s), boost, weighted = TT_CURVE[n], True, False
        label, row = f"c{n}", "torchtsetlin standard"
    dev = "gpu" if device == "cuda" else f"cpu{threads}"
    name = f"tt_{dataset}_{label}_{dev}{'_' + tag if tag else ''}_s{seed}"
    return dict(name=name, impl="tt", dataset=dataset, seed=seed, device=device, threads=threads,
                batch=TT_BATCH, epochs=epochs or EPOCHS[dataset], row=row,
                params=dict(clauses=n, T=T, s=s, boost=boost, weighted=weighted))


def lib(dataset, n, seed, batch=1, epochs=None):
    """The library model (`tt.FuzzyTsetlinMachine`, issue #29) at the prototype's setting."""
    mode = "seq" if batch == 1 else f"b{batch}"
    return dict(name=f"lib_{dataset}_c{n}_{mode}_s{seed}", impl="lib", dataset=dataset, seed=seed, batch=batch,
                params=fptm_params(dataset, n), epochs=epochs or EPOCHS[dataset],
                row="library" + ("" if batch == 1 else f", batch {batch}"))


def e8():
    """Issue #29, step 3: the library model against the prototype's records (same setting, same batch)."""
    out = []
    for seed in SEEDS:
        out += [lib(ds, n, seed, batch=TT_BATCH) for ds in ("mnist", "fmnist") for n in (20, 200)]
        out += [lib("mnist", n, seed) for n in (20, 200)]
    return out


def e1():
    return [dict(name=f"jl_example_mnist_t{t}", impl="jl_example", dataset="mnist(MLDatasets)", seed=0,
                 threads=t, epochs=1000, params={}, row=f"mnist.jl unchanged, {t} threads")
            for t in ("auto", 1)]


def e2():
    out = []
    for seed in SEEDS:
        for ds, n in (("xor", 20), ("mnist", 20), ("mnist", 200)):
            out += [proto(ds, n, seed), jl(ds, n, seed)]
    return out


def e3():
    out = []
    for seed in SEEDS:
        for ds in DATASETS:
            out.append(tt(ds, seed))
            for n in CLAUSES:
                out += [tt(ds, seed, n), jl(ds, n, seed), proto(ds, n, seed),
                        proto(ds, n, seed, tag="LF1", LF=1)]
    return out


def ablations(ds):
    """Option name -> prototype options that switch that one part back to the standard machine."""
    limit = FPTM[(ds, NATIVE[ds])][4]
    return {
        "LF1": dict(LF=1),
        "typeI-standard": dict(type_i="standard"),
        "neg-one": dict(negatives="one"),
        "budget-soft": dict(budget="soft"),
        f"limit{128 if limit != 128 else 240}": dict(include_limit=128 if limit != 128 else 240),
        "exclusive": dict(exclusive_literals=True),
        "empty-zero": dict(empty_predict="zero"),
    }


def e4():
    out = []
    for seed in SEEDS:
        for ds in ABLATION_DATASETS:
            out.append(proto(ds, NATIVE[ds], seed))
            for tag, opt in ablations(ds).items():
                out.append(proto(ds, NATIVE[ds], seed, tag=tag, **opt))
    return out


def e5():
    out = []
    for seed in SEEDS:
        for ds in BATCH_DATASETS:
            for n in (NATIVE[ds], 200):
                out.append(proto(ds, n, seed))
                out += [proto(ds, n, seed, batch=b) for b in BATCHES]
    return out


def e6():
    out = []
    for n in CLAUSES:
        for t in THREADS:
            out.append(jl("mnist", n, 0, threads=t, tag="speed", epochs=SPEED_EPOCHS))
            out.append(tt("mnist", 0, n, device="cpu", threads=t, tag="speed", epochs=SPEED_EPOCHS))
        out.append(tt("mnist", 0, n, device="cuda", tag="speed", epochs=SPEED_EPOCHS))
    return out


def smoke():
    """Seconds, not results: every implementation once, on small subsets."""
    sub = dict(subset=(2000, 1000))
    out = [dict(proto("xor", 20, 0, epochs=3), name="smoke_proto_xor"),
           dict(proto("mnist", 20, 0, epochs=2), name="smoke_proto_mnist_seq", **sub),
           dict(proto("mnist", 200, 0, batch=50, epochs=2), name="smoke_proto_mnist_b50", **sub),
           dict(proto("imdb", 200, 0, epochs=1, exclusive_literals=True, type_i="standard"),
                name="smoke_proto_imdb", **sub),
           dict(proto("cifar10", 20, 0, batch=50, epochs=1), name="smoke_proto_cifar10", **sub),
           dict(tt("mnist", 0, 200, epochs=2), name="smoke_tt_mnist_gpu", **sub),
           dict(tt("bc", 0, 20, device="cpu", threads=4, epochs=2), name="smoke_tt_bc_cpu"),
           dict(jl("xor", 20, 0, epochs=3), name="smoke_jl_xor"),
           dict(jl("mnist", 20, 0, threads=4, epochs=2), name="smoke_jl_mnist", **sub),
           dict(jl("imdb", 200, 0, epochs=1), name="smoke_jl_imdb", **sub)]
    return [dict(j, smoke=True) for j in out]


SWEEP_CLAUSES = (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
SWEEP_SUBSET = (10000, 10000)    # training and test examples of a sweep job
SWEEP_EPOCHS = 4                 # median of these


def sweep_params(n):
    """One FPTM setting for every clause count: S, L, LF of mnist.jl's 200-clause setting,
    T = 2 sqrt(n) (28 at 200 clauses, as there)."""
    return dict(clauses=n, T=max(2, round(2 * n ** 0.5)), s=200, L=16, LF=8, n_states=256, include_limit=128)


def sweep():
    """Speed against the clause count on MNIST (user, 2026-11-27): Tsetlin.jl on the CPU, the
    prototype and the standard machine on the GPU. Timing only."""
    out = []
    for n in SWEEP_CLAUSES:
        p = sweep_params(n)
        common = dict(dataset="mnist", seed=0, epochs=SWEEP_EPOCHS, subset=SWEEP_SUBSET, params=p)
        for t in (1, 32):
            out.append(dict(common, name=f"sweep_jl_c{n}_t{t}", impl="jl", threads=t, shuffle=True, index=False,
                            reps=3, row=f"Tsetlin.jl, CPU, {t} thread{'s' if t > 1 else ''}"))
        for b in (1, 100):
            out.append(dict(common, name=f"sweep_proto_c{n}_b{b}", impl="proto", batch=b,
                            row="prototype, GPU, " + ("sequential" if b == 1 else f"batch {b}")))
        out.append(dict(common, name=f"sweep_tt_c{n}_gpu", impl="tt", device="cuda", threads=None, batch=TT_BATCH,
                        params=dict(clauses=n, T=p["T"], s=10.0, boost=True, weighted=False),
                        row=f"torchtsetlin standard, GPU, batch {TT_BATCH}"))
    return out


PHASES = dict(e1=e1, e2=e2, e3=e3, e4=e4, e5=e5, e6=e6, e8=e8, smoke=smoke, sweep=sweep)


def jobs(phase):
    seen, out = set(), []
    for j in PHASES[phase]():
        if j["name"] not in seen:
            seen.add(j["name"])
            out.append(dict(j, phase=phase))
    return out


def table():
    L = ["# Settings (generated by `python code/jobs.py`, do not edit)", "",
         f"Seeds: {list(SEEDS)}. Epochs: " + ", ".join(f"{k} {v}" for k, v in EPOCHS.items()) + ".",
         f"Speed jobs: {SPEED_EPOCHS} timed epochs, threads {list(THREADS)}. Batch sizes of E5: {list(BATCHES)}.",
         f"Standard torchtsetlin rows learn in batches of {TT_BATCH}.", "",
         "## FPTM settings (Tsetlin.jl and the prototype)", "",
         "| Dataset | Clauses per class | T | S | L | LF | Include limit (of 256) | Source |", "|---|---|---|---|---|---|---|---|"]
    for (ds, n), (T, S, Lm, LF, lim, src) in FPTM.items():
        native = " (native)" if NATIVE[ds] == n else ""
        L.append(f"| {ds} | {n}{native} | {T} | {S} | {Lm} | {LF} | {lim} | {src} |")
    L += ["", "## Standard torchtsetlin machine", "",
          "| Dataset | Clauses per class | T | s | Boost true positive | Weighted | Source |", "|---|---|---|---|---|---|---|"]
    for ds, (n, T, s, boost, w, src) in TT_BEST.items():
        L.append(f"| {ds} | {n} | {T} | {s} | {boost} | {w} | {src} |")
    for n, (T, s) in TT_CURVE.items():
        L.append(f"| all | {n} | {T} | {s} | True | False | proposal |")
    L += ["", "## Ablation (E4): one option changed from the native FPTM", "",
          "| Tag | Change |", "|---|---|"]
    for tag, opt in ablations("mnist").items():
        L.append(f"| {tag} | {', '.join(f'{k}={v}' for k, v in opt.items())} |")
    L.append("| (imdb) limit128 | include_limit=128, because its native limit is 240 |")
    L += ["", "## Jobs per phase", "", "| Phase | Jobs | Prototype | Tsetlin.jl | torchtsetlin |", "|---|---|---|---|---|"]
    done = set()
    for ph in ("e1", "e2", "e3", "e4", "e5", "e6"):
        js = jobs(ph)
        new = [j for j in js if j["name"] not in done]
        done.update(j["name"] for j in js)
        c = lambda impl: sum(j["impl"].startswith(impl) for j in new)   # noqa: E731
        L.append(f"| {ph} | {len(js)} ({len(new)} new) | {c('proto')} | {c('jl')} | {c('tt')} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("\n".join(j["name"] for j in jobs(sys.argv[1])))
    else:
        print(table(), end="")
