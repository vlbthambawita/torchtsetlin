# Decisions

**D1. The initialisation depends on the clause function.** Every weight starts below 0 (all literals
excluded), but how far below is not a free choice:

- `smooth` and `graft` see `sum sigma(w_i)` over the False literals, about half of the `2F` of them. With
  `w = -log(2F)` that sum is about 1/2 and a clause starts near `exp(-1/2)`. With a fixed `w = -2` a clause on
  1 568 literals starts at `exp(-100)`, with no gradient at all.
- `ste` with the clipped identity passes gradients only where `|w| <= 1`. Its weights start at -0.5 (spread
  0.15, kept above -0.95). Started at -2, nothing ever moved.
- `linear` is a linear function of the literals until its relu cuts in, and a linear model has no signal on
  Noisy XOR: started far below 0 it stayed at chance in every seed. It starts at its kink, inclusion
  probability `LF / F`, and then solves Noisy XOR.

**D2. The straight-through value is computed as `hard + (soft - soft.detach())`.** The bracket is exactly 0.
Written `hard + soft - soft.detach()`, floating point gave clause outputs of 0.99999994 instead of 1.

**D3. The linear clause with a tolerance above 1 is exported as a `FuzzyTsetlinMachine`** with that
tolerance, because that is the model its relaxation relaxes. With tolerance 1 it is exported as a
`TsetlinMachine`, like the other functions. `FuzzyTsetlinMachine` has no clause weights, so that combination
raises an error.

**D4. Empty clauses.** While training, a clause with nothing included outputs 1, as in a Tsetlin machine
while it learns. The thresholded model uses the library's prediction rule: an empty clause does not vote.
For `ste` and `graft` the soft and thresholded accuracy can therefore differ although the forward pass is
exact; the difference is the empty clauses.

**D5. Selection in D1 uses the thresholded validation accuracy**, never the soft one and never the test set.
The MNIST sweep holds 5 000 training images out; `d1b` then trains on all 60 000 and reports the test set.

**D6. The piecewise-linear clause with a tolerance is close to a linear model on short clauses.** On Noisy
XOR with tolerance 2 the soft model reached 100 % and the thresholded fuzzy model 55 %. The learning test
therefore uses tolerance 1 for every function; D1 measures tolerance 8 on MNIST.

**D7. W&B.** One project, `TM_DIFF` (user, 2026-11-30), group = phase. Smoke runs are logged only with
`DTM_WANDB_SMOKE=1`.

**D8. The convolutional model trains with the prediction rule for empty clauses (2026-12-03).**
`ConvDiffTM` (phases `cv`, `cv2`) first used the flat model's learning rule (an empty clause outputs 1
while training). On Fashion-MNIST at 200 clauses per class 4-10 % of the clauses stayed empty, and
their constant votes, which the export to `ConvTsetlinMachine` drops, differ by class: after 2 epochs
the trained model was at 83 % on the validation split, the thresholded one at 26 %, and adding the
empty clauses' votes back gave 83 % exactly. So the conv model trains with the rule it is deployed
with (empty = 0, `train_empty_value=False`): the forward pass is then the exported model, with no
threshold gap. That alone let empty clauses die: an empty clause outputs 0 while its AND surrogate
`exp(-viol)` already reads 1, so a positive clause asked to fire was pushed to exclude more literals,
left the clipped identity's window and froze (the positive half of 4 of 10 classes after one
epoch). The surrogate is therefore multiplied by `1 - exp(-(n_included - min_p viol))` (the included
literals that are True in the best patch), whose gradient raises the literals that are True in the
best patches (Type I feedback for an empty clause). The factor passes only gradients that raise it:
two-sided, "become empty" was a cheap way to output 0 (70 % empty clauses after 5 epochs). With it:
no empty clauses, no gap, 84.7 % thresholded validation accuracy after 5 epochs (a check of the
code, not a result). The flat model is unchanged (its `ste` runs had no empty clauses).
`tests/test_convdifftm.py` pins the forward pass, the gradients and the one-sided factor.
