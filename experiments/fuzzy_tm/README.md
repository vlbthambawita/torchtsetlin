# Fuzzy-Pattern Tsetlin machine: test before it goes into the library (issue #26)

[Tsetlin.jl](https://github.com/BooBSD/Tsetlin.jl) implements the Fuzzy-Pattern Tsetlin Machine (FPTM,
arXiv:2508.08350). This programme tests its ideas with a prototype outside the library, against the
standard torchtsetlin machine and against Tsetlin.jl itself. The results decide, feature by feature, what
is added to `src/torchtsetlin` (the gate rules are in the issue). `src/torchtsetlin` is read-only here.

## What is here

| File | What it is |
|---|---|
| `code/fuzzy.py` | the prototype (`FuzzyTM`): plain PyTorch, flat inputs, classification, CPU or GPU. Every difference from the standard machine is an option |
| `code/reference.py` | a per-example port of Tsetlin.jl's `feedback!` with explicit loops, for the tests only |
| `code/fptm.jl` | adapter: trains Tsetlin.jl on the same arrays and writes one JSON record |
| `code/data.py` | the Booleanized datasets (five from `paper_experiments`, CIFAR-10 built here) |
| `code/jobs.py` | every setting and the job list of every phase; prints `SETTINGS.md` |
| `code/run.py` | runs the jobs of one phase, one record per job in `results/runs/` |
| `code/report.py` | writes `REPORT.md` from the records |
| `tests/` | prototype against the reference on fixed draws (every option), `LF = 1` against torchtsetlin's clause output, learning tests |
| `DECISIONS.md` | choices made while building, and what differs from Tsetlin.jl |

## Run it

```bash
cd experiments/fuzzy_tm
./setup.sh                              # Julia 1.13.4 and Tsetlin.jl 0ad6747 into .cache/, data, tests, smoke run
python code/jobs.py                     # the settings table (review it before any measured run)
python code/run.py e2 --device cuda:0   # one phase; finished jobs are skipped, safe to restart
python code/report.py                   # REPORT.md
```

Julia, its package depot and Tsetlin.jl live in `.cache/` (git-ignored). Nothing is written to `~/.julia`.

| Phase | What runs |
|---|---|
| `smoke` | every implementation once on small subsets (seconds; `results/smoke/`, git-ignored) |
| `e1` | Tsetlin.jl's `examples/MNIST/mnist.jl` unchanged, all threads and one thread |
| `e2` | prototype (sequential) against Tsetlin.jl (one thread) at identical settings |
| `e3` | six datasets, clause curve: standard torchtsetlin, Tsetlin.jl, prototype, prototype with `LF = 1` |
| `e4` | ablation: one option changed from the native FPTM |
| `e5` | prototype with batch updates (10, 50, 200, 1 000) against sequential |
| `e6` | speed of Tsetlin.jl and of the standard machine (run alone on the machine) |

Useful options: `--impl proto|jl|tt` and `--only <part of the job name>` select jobs; two runners can share
a phase (for example one per GPU with `--device cuda:0` and `--device cuda:1`, or the `jl` jobs on the CPU
next to the `proto` jobs on a GPU). Do not run anything else on the CPU during `e6` and `e1`.

## State

Built and smoke-tested on 2026-11-26. Measured (seed 0, `REPORT.md`): E1, E2, the clause sweep (2026-11-27),
E4 and E5 on MNIST and Fashion-MNIST, and the standard-machine rows of E3 on those two datasets (2026-11-29).
E8 (2026-11-29/30): the library model `tt.FuzzyTsetlinMachine` (issue #29) against the prototype's records.
Not run: E3 on the other four datasets, the Tsetlin.jl rows on Fashion-MNIST, the IMDb ablation, E6.
