# Differentiable Tsetlin machine: prototype and experiment

Each (clause, literal) pair holds a real weight `w` instead of an integer automaton. The literal is included
when `w > 0`. The weights are trained by PyTorch backpropagation (`loss.backward()`, Adam), then thresholded
and exported to an ordinary `tt.TsetlinMachine`, which predicts with the library's own clause code.

Plan (private repository): `torchtsetlin_plans/experiments/diff_tm/PLAN.md`. `src/torchtsetlin` is read-only
here. **The headline number of every run is the accuracy of the thresholded model.** The accuracy of the
soft model is reported next to it, never instead.

## The prototype (`code/difftm.py`)

`DiffTM` is an `nn.Module` in the layout of `TsetlinMachine` (class-owned clauses, half of them with negative
polarity, literals `[x | NOT x]`). The switch `clause=` chooses how a clause is computed while training:

| `clause` | Forward pass | Backward pass |
|---|---|---|
| `smooth` | `prod (1 - sigma(w_i)(1 - l_i))`, in log space as `exp(-(1 - l) @ softplus(w))` | autograd |
| `linear` | `relu(1 - failed_soft / LF)`: the clause of `FuzzyTsetlinMachine`, relaxed | autograd |
| `ste` | the exact Boolean clause on the mask `[w > 0]` | a clipped identity (or a sigmoid's derivative) for the threshold, `exp(-failed)` (or the linear clause) for the AND |
| `graft` | the exact Boolean clause | the gradient of `smooth` at the soft point (RRL's gradient grafting) |

`to_tsetlin()` returns a `TsetlinMachine` with the automata at the include boundary where `w > 0` (a
`FuzzyTsetlinMachine` for the linear clause with a tolerance above 1). Loss: cross-entropy on the class sums,
or the Tsetlin margin as a loss. A penalty on the expected clause length keeps clauses short.

## Checks (`tests/`, 49 tests, CPU and CUDA)

- The thresholded model equals the exported library model: votes, clause outputs, predictions, rules.
- `smooth` equals the product formula literal by literal, and the Boolean clause for saturated weights.
- `linear` equals the fuzzy clause for hard inclusion; with a tolerance it exports a `FuzzyTsetlinMachine`.
- `ste` and `graft` compute exactly the Boolean clause in the forward pass, for any weights.
- Gradients of `smooth` and `linear` against finite differences; the straight-through gradient equals its
  substitute; `graft` has the smooth clause's gradient.
- Every function learns Noisy XOR and keeps it after thresholding (the grafted one less reliably).

## Phases built so far (`SETTINGS.md`, generated)

| Phase | Runs | What |
|---|---|---|
| `d1` | 114 | Noisy XOR and parity at the base setting (4 functions, 3 seeds); flat MNIST at 200 clauses per class with 5 000 images held out: every function at 3 learning rates x 2 temperatures x 3 sparsity penalties, seed 0 |
| `d1b` | 15 | Flat MNIST, full training set, 3 seeds per function at the sweep setting with the best thresholded validation accuracy (`python code/report.py --choose`) |

Gate after D1 (plan, section 7): at least one function within 1 pp of the standard machine at the same size
(93.37 %, `experiments/fuzzy_tm`) after thresholding, with a gap of at most 2 pp, and Noisy XOR solved. D2 and
later phases are defined after it.

## Run it

```bash
cd experiments/diff_tm
./setup.sh                        # environment, MNIST, the 49 checks, smoke run
./run.sh d1 4                     # four runners on the GPU this shell sees
python code/report.py --choose    # when d1 is done: REPORT.md and the settings of d1b
./run.sh d1b 2
./status.sh
```

W&B: project `TM_DIFF` (entity `simulamet_mlc`, `https://api.forge.coreweave.com`), group = phase. Per epoch:
`hard_acc`, `soft_acc`, `gap`, `mean_clause_len`, `frac_empty_clauses`, `frac_dead_clauses`, `loss`,
`train_s`. `DTM_WANDB=0` turns it off. The records in `results/runs/` are the source of the report.

## First look (RTX 3090, 6 epochs of flat MNIST with a validation split, not a result)

| Clause function | Thresholded accuracy | Soft accuracy | Note |
|---|---|---|---|
| `ste` | 96.2 % | 96.2 % | 23 literals per clause; a quarter of the clauses never match |
| `graft`, learning rate 0.03 | 92.1 % | 92.1 % | |
| `smooth` | 10 % | 91 % | the soft model learns without ever moving a weight above 0, so the thresholded model is empty |
| `linear`, tolerance 1 and 8 | 10 to 26 % | 93 to 94 % | the same failure, mostly |

About 0.5 s per epoch. The whole of `d1` is roughly half an hour on one GPU.

## State

D0 done on 2026-11-30: prototype, export, checks, harness, settings table, smoke run. No measured runs: the
settings in `SETTINGS.md` are to be confirmed first (rule C3 of the plan).
