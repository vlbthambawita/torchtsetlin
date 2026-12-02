# Ising-coupled Tsetlin machine clauses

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
