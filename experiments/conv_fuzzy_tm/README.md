# Convolutional fuzzy Tsetlin machine: prototype and experiment (GitHub #30)

Does the fuzzy clause of `tt.FuzzyTsetlinMachine` help a convolutional Tsetlin machine? Stage 1 of the
issue: a prototype outside the library, tested against `tt.ConvTsetlinMachine`. `src/torchtsetlin` is not
changed here.

## The prototype (`code/convfuzzy.py`)

`ConvFuzzyTM` subclasses the library's patch machinery (`_ConvMixin`) and `FuzzyTsetlinMachine`.

| | Rule |
|---|---|
| Patch output | `max(0, LF - failed_p)`: `failed_p` = included literals that are False in patch `p` |
| Clause output | the maximum over the patches (the ordinary OR at `LF = 1`); the clause matches when it is above 0 |
| Which patch learns | one patch per feedback event, by `patch_rule`: `uniform` among the patches with output above 0 (as ConvTM), `best` (largest output, ties at random) or `weighted` (probability proportional to the output) |
| Feedback | the flat fuzzy rules on that patch's literals; a clause that matches no patch forgets with probability `1/s`; the literal limit is a gate |
| Clause weights | optional (`clause_weights=True`): +1 per Type I and -1 per Type II event of a matching clause, at least 1 |

Evaluation is dense (the `(batch, patches, clauses)` outputs are built), with no fused kernel and no CUDA
graph. The counts go through the library's fuzzy commits unchanged.

## Checks (`tests/`, 31 tests, CPU and CUDA)

- A window over the whole image, without position bits, trains **state for state** like
  `FuzzyTsetlinMachine` on the flattened input (batch and sequential mode).
- With `LF = 1` the clause outputs and votes equal `ConvTsetlinMachine`'s.
- Single examples match a per-example loop reference (the flat port of Tsetlin.jl's `feedback!`, applied to
  the patch a clause is given), state for state, for the three patch rules.
- The patch rules pick what they say; weights follow the matching events; literal masks, include caches,
  and prediction without random numbers.

## Phases (`SETTINGS.md`, generated)

| Phase | Runs | What |
|---|---|---|
| `price` | 8 | 40 timed updates of the largest shapes: seconds per epoch and memory. Run it alone on a GPU |
| `e1` | 58 | MNIST and Fashion-MNIST with 5 000 training images held out: the three patch rules (20 and 200 clauses per class, 3 seeds) and a sweep of `s`, tolerance and literal limit (200 clauses, seed 0). Validation accuracy decides |
| `e2` | 42 | Against `ConvTsetlinMachine` at the same clause counts. MNIST, Fashion-MNIST: 20, 200, 2 000 clauses per class, 3 seeds, test accuracy at the last of 30 epochs. CIFAR-10: 200, 2 000, 8 000 clauses per class, seed 0, the reference programme's split and early stopping |

`python code/report.py --choose` after `e1` writes `results/choice.json` (the best sweep setting; the patch
rule stays `uniform` unless another one is ahead by more than 0.2 pp), and `e2` uses it. The issue's E3
(ablation) and E4 (batch size) start from the best row of `e2` and are defined after it.

W&B: CIFAR-10 runs go to `simulamet_mlc/TM_CIFAR` (group `cfc`, the fields of the existing runs), the
others to `simulamet_mlc/TM_CONV_FUZZY` (group = phase). `CFC_WANDB=0` turns it off.

## Run it (A100 server)

```bash
git pull
cd experiments/conv_fuzzy_tm
./setup.sh                        # environment, data, the 31 checks, smoke run
./run.sh price                    # alone on one GPU, a few minutes
./run.sh e1 4                     # four runners per GPU; repeat in the sessions of other GPUs
python code/report.py --choose    # when e1 is done: REPORT.md and the setting of e2
./run.sh e2 2                     # two runners per GPU (the 8 000-clause CIFAR-10 runs are large)
./status.sh
python code/report.py
```

Runners share a phase through lock files. `./stop.sh` stops after the current epoch; a restarted run
continues from its checkpoint (every 10 epochs; not a bit-for-bit continuation).

## What to expect (RTX 3090, not results)

Pilot, 3 epochs on a third of MNIST, 200 clauses per class: ConvTM 97.0 %, the prototype 96.6 to 98.2 %
depending on the setting (`s` 50 was best, which is why the starting point uses it); clause weights at the
unweighted `T` were clearly worse (93.2 %).

| Shape | Prototype | ConvTM |
|---|---|---|
| MNIST, 2 000 clauses per class | 15 s per epoch, 1.5 GiB | 4 s, 0.3 GiB |
| CIFAR-10, 200 clauses per class | 5 s, 2.0 GiB | 3 s, 1.7 GiB |
| CIFAR-10, 2 000 clauses per class | 32 s + 11 s evaluation, 7.3 GiB | 10 s + 2 s, 2.7 GiB |
| CIFAR-10, 8 000 clauses per class | more than the 3090's 24 GB | 34 s + 6 s, 2.8 GiB |

## State

E0 of the issue done on 2026-11-29: prototype, checks, harness, smoke run. No measured runs.
