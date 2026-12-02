# Ising-coupled Tsetlin machine clauses

"Ising-coupled" is a name by analogy: the mechanism is Ising-inspired pairwise biases on the automata, with no claim of an
Ising stationary law or a phase transition (review of 2026-12-02 in the private plans repository).

Pairwise couplings between the automata of a Tsetlin machine while it learns; inference is unchanged
(ordinary clauses). Plan and idea note (private repository): `torchtsetlin_plans/experiments/Ising_TM/`.
`src/torchtsetlin` is read-only here.

Three couplings on the occupancy `n` (1 = included) of every (clause, literal) pair (`code/ising.py`):

| Coupling | Field on a literal | Direction |
|---|---|---|
| `spatial` | share of its 8 spatial neighbours (same clause) that are included | towards include |
| `contradiction` | 1 if its negation is included in the same clause | towards exclude |
| `diversity` | share of the other clauses of the same class and polarity that include it | towards exclude |

Two ways to apply them:

- **Path A.** A library `TsetlinMachine`; after every `update()` each automaton moves one state with
  probability `strength * field` (`ising.coupling_step`).
- **Path B.** `DiffTM` of `experiments/diff_tm` with the straight-through clause; `strength * energy` is added to
  the loss, and the gradient of the energy on the occupancy is the field (`ising.energy`).

Checks: `python -m pytest tests -q` (fields against per-pixel loops, the coupling step against a per-automaton
reference including the ends of the state range, the energy gradient, the clause statistics).

## First try (`pilot`, 66 runs)

Flat MNIST, Fashion-MNIST (200 clauses per class) and CIFAR-10 (500, 3-level colour thermometer), validation split,
seed 0, 30 epochs, both paths: the uncoupled model, each coupling at three strengths, and the spatial coupling on a
shuffled neighbourhood. Untuned; it asks whether the couplings do anything.

```bash
python code/run.py pilot --device cuda:0     # several of these can run side by side (lock files)
python code/report.py                        # REPORT.md
```

W&B: project `TM_ISING` (entity `simulamet_mlc`), group = phase; `ISING_WANDB=0` turns it off. The data and the
`DiffTM` model come from `experiments/diff_tm/code` (run its `./setup.sh` once on a new machine).

## Complete examples

`code/full.py` (flat MNIST, done, `REPORT_mnist_full.md`) and `code/full_cifar.py` (flat CIFAR-10) train the
Ising-coupled machine (diversity coupling 0.1) against `TsetlinMachine` and `FuzzyTsetlinMachine` with the same
clauses, `T`, batch, data and stopping rule. W&B project `TM_ISING`; reference runs are named `REF_...` and tagged
`REF`.

CIFAR-10 (15 runs, seed 0): 1 000 / 2 000 / 4 000 clauses per class with augmentation (random crop after padding 4,
horizontal flip), 2 000 also without it. Early stopping: any improvement of the validation accuracy restarts the
patience of 75 epochs. Activation maps of the predictions for 8 test images at epoch 1 and every 20 epochs
(`results/full_cifar/maps/`, W&B `activation_maps`). On the A100 server, in each of the four tmux sessions:

```bash
git pull
cd experiments/ising_tm
export CUDA_VISIBLE_DEVICES=<this session's GPU>
./run_cifar_full.sh                       # one runner per GPU
python code/full_cifar.py report          # any time: REPORT_cifar_full.md and figures/full_cifar/
```

It needs the data of `experiments/diff_tm` (`../diff_tm/setup.sh` once per machine). `ISING_TINY=1 ISING_WANDB=0
python code/full_cifar.py run` is a dry run of the script in a minute (it writes to `results/smoke/`).

Measured on an RTX 3090 (50 batches, not a result): training time per epoch about 3 s (`TsetlinMachine`), 19 s
(Ising-coupled) and 8 s (fuzzy, s 400) at 1 000 clauses per class, twice that at 2 000; 5 to 13 GiB. The fuzzy
machine at s 10 needs about 27 GiB per 1 000 clauses per class and is not run at 4 000 (`LIBRARY_GAPS.md`).

## The missing checks on CIFAR-10 (`code/missing.py`, built 2026-12-02, no measured runs yet)

Plan (private repository): `torchtsetlin_plans/experiments/Ising_TM/PLAN_cifar10_missing.md`. What the earlier phases left
open: the lock-in strength, coupling annealing, the mechanism controls, combined couplings and paired confirmation seeds.
Flat CIFAR-10 only, 1 000 clauses per class, both paths, augmentation, early stopping with a patience of 75 epochs in every
run, activation maps and per-class occupancy maps at epoch 1, every 20 epochs and at the best epoch.

| Phase | What | Runs |
|---|---|---|
| `lock` | each coupling alone at a grid of constant strengths (spatial 7, diversity 5), both paths, seed 0 | 26 |
| `anneal` | short decay, long decay and delayed onset at the working strength and the next one above it | up to 24 |
| `ctrl` | shuffled neighbourhood, symmetric field, boundary control, gated coupling, Drop Clause, literal budget, `s`, sparsity penalty, combined couplings, saturated include weights | up to 25 |
| `conf` | seeds 1 to 3: the baseline, the arms that passed and their controls; paired differences | depends on `ctrl` |

Each phase is built from the finished phase before it (`python code/missing.py choose <phase>` writes
`results/missing/choice_<phase>.json`; the launcher does it). On the A100 server, in each tmux session:

```bash
git pull
cd experiments/ising_tm
export CUDA_VISIBLE_DEVICES=<this session's GPU>
./run_missing.sh price                    # once: seconds per epoch and peak memory per arm (planning only)
./run_missing.sh lock                     # then anneal, ctrl, conf; a second argument keeps only matching runs (A_, B_)
python code/missing.py report             # any time: REPORT_cifar_missing.md and figures/missing/
```

Sessions share the list of a phase through lock files, so several can run on one GPU if the memory allows.
`ISING_TINY=1 ISING_WANDB=0` gives a dry run of all four phases in a few minutes (it writes to `results/smoke/missing/`).
W&B: project `TM_ISING`, groups `miss_lock`, `miss_anneal`, `miss_ctrl`, `miss_conf`.

New in `code/ising.py` for this: `step` (any number of couplings from one snapshot, its own random stream, an optional
clause mask), the symmetric spatial field (`norm="sym"`), `boundary_field` (the spin form), `exact_energy`, `schedule_factor`,
`order_parameter`, `occupancy_maps`. Checked in `tests/test_missing.py`. Also checked once by hand (2026-12-02): an
interrupted run continues to the same record as an uninterrupted one, on both paths; a run is repeatable bit for bit; the
cache refresh that the coupling step triggers does not change training by itself.

Cost of one epoch at full size on the local RTX 3090 (`./run_missing.sh price`, 50 batches, planning only, not a result;
`results/missing/price_mimir.json`): Path A 3 s uncoupled, 26 s with one coupling, 34 s with all three, about 4 GiB;
Path B 16 s uncoupled, 24 to 29 s with one coupling, 32 s with all three, about 7 to 8 GiB. The numbers for the A100s come
from the same command there.
