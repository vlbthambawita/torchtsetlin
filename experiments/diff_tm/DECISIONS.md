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
