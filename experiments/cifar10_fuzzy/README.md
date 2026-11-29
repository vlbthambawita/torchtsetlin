# Fuzzy-Pattern Tsetlin machine on flat CIFAR-10

Question (user, 2026-11-29): how does `tt.FuzzyTsetlinMachine` (torchtsetlin 0.8.1) do at the best
parameters of W&B `simulamet_mlc/TM_CIFAR`, adapted to the fuzzy model, on the A100 server?

## What "best parameters" means here

The fuzzy model takes flat inputs only. The best runs of `TM_CIFAR` are convolutional (77.5 % for a
joint team, 74.8 % for one ConvTM with 64 000 clauses per class) and have no fuzzy counterpart yet. The
reference is therefore the **best flat run**:

| | Reference: `flat_c4000_b64_Tscaled_s0` (group `grid`) |
|---|---|
| Model | `TsetlinMachine`, 4 000 clauses per class, T 100, s 10, literal budget 32 (soft), unweighted |
| Input | 3-level colour thermometer, 9 216 features |
| Training | batch 64; 45 000 / 5 000 / 10 000 split; early stopping on validation accuracy (patience 25, at least 30 epochs) |
| Result | **54.41 %** test accuracy at the best-validation epoch (113 epochs) |

Data, split, encoding and the stopping rule are taken from the reference programme's own code
(`experiments/cifar10_batch_clauses/code/common.py`), and the validation split is checked against its
committed hash, so only the model differs.

## The runs

Nine runs, one seed (`SETTINGS.md`, generated):

- **Group A, the reference's size.** 4 000 clauses per class, T 100 and the literal limit 32 are kept.
  What cannot be copied is chosen around Tsetlin.jl's setting for 2 000 clauses: `s` 400 (in the fuzzy
  model `s` only forgets in clauses that do not match; the reference's 10 is one run of its own) and
  `max_failed_literals` 4, with 1 and 8 next to it. Two more: Tsetlin.jl's literal limit 12, and one
  negative class per example as in the reference machine.
- **Group B, fewer clauses.** Tsetlin.jl's three MNIST settings unchanged: 2 000, 200 and 20 clauses per
  class.

W&B: project `TM_CIFAR`, group `cfz`, run names as in `SETTINGS.md`, the same per-epoch fields and summary
fields as the reference runs (`test_acc_at_best`, `best_val_acc`, `mean_clause_len`, ...).

## Run it (A100 server)

```bash
git pull
cd experiments/cifar10_fuzzy
./setup.sh        # environment check (torchtsetlin >= 0.8.1 from this checkout), CIFAR-10, smoke run
./run.sh          # one runner on the GPU this shell sees; repeat in the sessions of other GPUs
./status.sh
python code/report.py     # REPORT.md
```

A 4 000-clause run needs about 25 GiB of GPU memory, so an 80 GB A100 takes two runners (`./run.sh 2`).
Runners share the list through lock files. `./stop.sh` stops after the current epoch; a restarted run
continues from its checkpoint (written every 10 epochs; the random streams restart, so it is not a
bit-for-bit continuation). The best-validation model of every run is kept in `models/` (git-ignored).

## What to expect (RTX 3090, pilot of a few epochs, not a result)

| Setting | Validation % | After | Seconds per epoch |
|---|---|---|---|
| 20 clauses per class | 42.9 | 30 epochs | 0.7 |
| 200 clauses per class | 50.7 | 30 epochs | 5 |
| 2 000 clauses per class | 51.5 | 8 epochs | 14 |

The model learns flat CIFAR-10 at Tsetlin.jl's MNIST settings. In the first epoch a clause includes
thousands of literals (the first Type I event of an empty clause includes every true literal); they are
forgotten over the next epochs until the clause is near its limit. 4 000 clauses per class did not fit the
3090's 24 GB.

## State

Built on 2026-11-29: setup and smoke run pass locally. No measured runs.
