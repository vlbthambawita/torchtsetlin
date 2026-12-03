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

## Phases (`SETTINGS.md`, generated)

| Phase | Runs | What |
|---|---|---|
| `d1` | 114 | Noisy XOR and parity at the base setting (4 functions, 3 seeds); flat MNIST at 200 clauses per class with 5 000 images held out: every function at 3 learning rates x 2 temperatures x 3 sparsity penalties, seed 0 |
| `d1b` | 15 | Flat MNIST, full training set, 3 seeds per function at the sweep setting with the best thresholded validation accuracy (`python code/report.py --choose`) |
| `d2` | up to 76 | The functions that pass the gate (at most two) against the automata, flat inputs. MNIST and Fashion-MNIST at 20 / 200 / 2 000 clauses per class, 3 seeds, with `TsetlinMachine` and `FuzzyTsetlinMachine` trained here on the same arrays. CIFAR-10 (3-level colour thermometer) at 2 000 and 4 000 clauses per class, seed 0, against the runs of `experiments/cifar10_fuzzy` (`results/reference.json`) |

Gate after D1 (plan, section 7): a function goes on to `d2` if its thresholded validation accuracy on MNIST is
within 1 pp of the standard machine at the same size (93.37 %, `experiments/fuzzy_tm`). If none does, `d2`
has no runs and the programme ends with the D1 report. D3 and later phases are defined after `d2`.

## Convolutional ste on Fashion-MNIST (phases `cv`, `cv2`)

`code/convdifftm.py::ConvDiffTM` is the straight-through model with the input structure of
`ConvTsetlinMachine`: 10x10 windows of the 28x28 image with position bits, literals `[x | NOT x]` per
patch, a clause True iff it matches at least one patch. The forward pass is exact (the clause on
`[w > 0]`, an AND per patch and an OR over the patches, empty clauses do not vote). The backward
pass uses the clipped identity for the threshold, `exp(-viol)` for the AND and, for the OR, either
`exp(-min_p viol)` (`max`: the gradient goes to the best patches) or a soft minimum (`lse`). See
DECISIONS D8 for the empty-clause rule. It exports to `tt.ConvTsetlinMachine`; the library evaluates.
`tests/test_convdifftm.py`: export = library model, a one-patch model = the flat `ste`, the
gradients, the empty-clause factor, 2D Noisy XOR learned and kept after thresholding.

| Phase | Runs | What |
|---|---|---|
| `cv` | 24 | 200 clauses per class, seed 0, 30 epochs, 5 000 training images held out: learning rate 0.003 / 0.01 / 0.03 x sparsity penalty 1e-4 / 1e-3 x OR substitute `max` / `lse` (tau 0.25) x gate noise 0 / 0.05 |
| `cv2` | 18 | the `cv` choice (`python code/report.py --choose-cv`, best thresholded validation accuracy) at 20 / 200 / 2 000 clauses per class, 3 seeds, 60 epochs, against `ConvTsetlinMachine` trained here on the same arrays (weighted, T = 2.5 x clauses, s 5, batch 32: the reference setting of `experiments/conv_fuzzy_tm`); test accuracy at the best validation epoch |

On the A100 server, after `git pull` (and `./setup.sh` if this checkout has not run it), in each of
the four tmux sessions:

```bash
./run_conv.sh            # cv, the choice (once), cv2; 4 runners on this session's GPU
```

Expected on a 3090 (not a result): about 5 s per epoch at 200 clauses per class (1.5 GiB), 31 s at
2 000 (14 GiB; `lse` 55 s). W&B groups `cv` and `cv2` in `TM_DIFF`.

## Run it on the A100 server: four tmux sessions, one GPU each

```bash
git pull
cd experiments/diff_tm
./setup.sh               # once, in any session: environment, data, the 49 checks, smoke run
```

Then the same command in each of the four tmux sessions:

```bash
./run_session.sh         # 4 runners on this session's GPU; ./run_session.sh 2 for fewer
```

Every session works through the same list in order: `d1`, the choice of the settings (made once, by
whichever session gets there first), `d1b`, then `d2` (the CIFAR-10 runs last, one per GPU: about 22 GiB
at 4 000 clauses per class). Lock files keep two runners off one run, and a session waits while runs of
the current phase are still in progress elsewhere. The script stays in the foreground and prints one line per
phase; detach from tmux as usual. It is safe to restart: finished runs are skipped. `./stop.sh` stops all
sessions after their current epoch. `./status.sh` and `python code/report.py` work at any time.

Single phases by hand: `./run.sh d1 4`, `python code/report.py --choose`, `./run.sh d1b 4`, `./run.sh d2 4`.

Expected time on the 3090 (not a result): about 0.5 s per MNIST epoch at 200 clauses per class; flat CIFAR-10
32 s per epoch at 2 000 clauses per class (11 GiB) and 65 s at 4 000 (22 GiB). The automata references at
2 000 clauses per class and the CIFAR-10 runs are the longest part.

`DTM_TINY=1 DTM_WANDB=0 ./run_session.sh 2` runs the whole chain on tiny settings in about a minute (a test of
the script, not an experiment; use it in a copy of the folder, because it writes records).

W&B: project `TM_DIFF` (entity `simulamet_mlc`, `https://api.forge.coreweave.com`), group = phase. Per epoch:
`hard_acc`, `soft_acc`, `gap`, `mean_clause_len`, `frac_empty_clauses`, `frac_dead_clauses`, `loss`,
`train_s`. `DTM_WANDB=0` turns it off. The records in `results/runs/` are the source of the report.

## Stochastic machines (`ab`, `sc`)

Idea note (private repository): `torchtsetlin_plans/experiments/diff_tm/stochastic_memory_and_backpropagation_in_tsetlin_machines.md`.
`DiffTM(gate_noise=g)` adds logistic noise of scale `g` to every weight before the threshold while training, so a
literal is included with probability `sigma(w / g)` and backpropagation learns that probability. The deployed
model is the stochastic machine: every time a clause is evaluated each literal is drawn anew. Its accuracy is
measured exactly from `DiffTM.fire_probability` (one firing, 8 firings added, and the expected machine).

- `ab` (189 runs, done on the 3090 / 3080): Noisy XOR, parity and flat MNIST, four arms, 3 seeds. Results in `REPORT.md`.
- `sc` (30 runs): flat CIFAR-10 at 1 000 / 2 000 / 4 000 clauses per class, 5 arms, with and without augmentation,
  early stopping with patience 75. One run per GPU:

```bash
git pull                      # if REPORT.md is modified here: git checkout REPORT.md first (it is generated)
cd experiments/diff_tm
./setup.sh                    # only if this machine has not run it yet
export CUDA_VISIBLE_DEVICES=<this session's GPU>
./run.sh sc 1                 # in each tmux session; returns at once, the runner stays in the background
./status.sh                   # progress;  ./stop.sh  stops after the current epoch (a checkpoint is written)
```

Runs are taken in order, small models first. Measured on the 3090 (smoke, 40 batches): 5 to 7 GiB and 12 to 20 s
per training epoch at 1 000 clauses per class, 12 to 14 GiB and 28 to 40 s at 2 000; 4 000 is about twice that
(about 28 GiB). 8 000 clauses per class (about 56 GiB) is not in the list. A stopped or crashed run continues from
its last checkpoint (`models/`, every 25 epochs, up to 18 GB per running model at 4 000 clauses per class;
`DTM_CKPT=0` turns them off). W&B group `sc`.

## First look (RTX 3090, 6 epochs of flat MNIST with a validation split, not a result)

| Clause function | Thresholded accuracy | Soft accuracy | Note |
|---|---|---|---|
| `ste` | 96.2 % | 96.2 % | 23 literals per clause; a quarter of the clauses never match |
| `graft`, learning rate 0.03 | 92.1 % | 92.1 % | |
| `smooth` | 10 % | 91 % | the soft model learns without ever moving a weight above 0, so the thresholded model is empty |
| `linear`, tolerance 1 and 8 | 10 to 26 % | 93 to 94 % | the same failure, mostly |

About 0.5 s per epoch. The whole of `d1` is roughly half an hour on one GPU.

## State

D0 done on 2026-11-30: prototype, export, checks, harness (phases `d1`, `d1b`, `d2`), the session script for
four tmux sessions, settings table, smoke run and a dry run of the whole chain. No measured runs.
