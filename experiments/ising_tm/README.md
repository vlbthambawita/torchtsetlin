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
