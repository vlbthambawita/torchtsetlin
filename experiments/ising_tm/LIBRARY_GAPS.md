# Library gaps found in this programme (`src/torchtsetlin` is read-only here)

**LG-1. `FuzzyTsetlinMachine` with a small `s` needs very much memory on wide inputs (0.8.3, found 2026-12-02).**
Flat CIFAR-10 on the 3-level thermometer (18 432 literals), batch 64, tolerance 4, literal limit 32: at
`s = 10` an update peaks at 13.8 GiB with 500 clauses per class and runs out of memory on a 24 GiB card with
1 000 (in `functional.sample_forget_events`, called from `apply_fuzzy_feedback`). At `s = 400` the same model
needs 3.0 GiB at 500 clauses per class. The forgetting events are drawn for all clauses at once and their
number grows with `1 / s`. `s = 10` is not a sensible setting for this model (`experiments/cifar10_fuzzy`),
so this only limits the "same T and s" reference of `code/full_cifar.py`, which is not run above 2 000
clauses per class. A fix would draw the events in row blocks.
