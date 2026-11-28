# Decisions

**D1. One update routine for sequential and batch.** Within one example, Tsetlin.jl's classes, banks and
clauses do not depend on each other: the votes of a class are computed before its feedback, the two banks
are disjoint, and a clause only changes itself. The prototype therefore computes all events of an example
from the state at its start. A batch of one is the algorithm of Tsetlin.jl with one thread; a larger batch
sums the events of its examples and applies them once (the torchtsetlin way).

**D2. Random streams differ.** Tsetlin.jl picks clauses and Type Ib literals by geometric jumps; the
prototype draws one uniform per clause and per literal. Both give independent events with the same
probability. Runs of the two can only be compared statistically (phase E2).

**D3. `exclusive_literals` is a simplified rule.** Tsetlin.jl fixes contradictions word by word, only in
the 64-bit words an update touches, so its include masks are not a function of the states alone. The
prototype applies the same formula (`x` wins unless `NOT x` was included before) to the whole clause after
every event. No example of Tsetlin.jl turns the option on.

**D4. Labels are integers.** With Bool labels Tsetlin.jl builds one machine with `n` positive and `n`
negative clauses. The adapter always passes integer labels, so two-class data gets two classes with
`n / 2` positive and `n / 2` negative clauses each, the layout of the prototype.

**D5. CIFAR-10 bits.** Tsetlin.jl has no flat CIFAR-10 example (its examples use a long preprocessing
script). Here: 4 thermometer bits per colour value (thresholds 51, 102, 153, 204), 12 288 bits. Proposal.

**D6. Julia compile time.** Clause count and `LF` are type parameters in Tsetlin.jl. The adapter first
trains a model of the same type on 256 examples and predicts with it; that time is recorded as
`compile_s` and is not part of any epoch time.

**D7. Tsetlin.jl's evaluation is outside the training time.** The adapter calls the one-epoch
`train!(tm, X, Y)` and `predict` itself and times them apart.

**D8. Standard machine rows learn in batches of 50** (the library's fast path; sequential costs minutes
per MNIST epoch). Batch 10 to 50 matches sequential on Noisy XOR (`docs/benchmarks.md`).

**D9. One more ablation than the issue lists:** `empty-zero` (an empty clause does not vote when
predicting, torchtsetlin's rule), because the audit found that Tsetlin.jl lets it vote.

**D10. No W&B.** Runs are short and local; the records in `results/runs/` are the only log.

**D11. Seed 0 only** (user, 2026-11-27). With one run per cell there is no seed spread: E2's agreement
rule falls back to its fixed part (difference of at most 0.5 pp), and the report shows single values.
