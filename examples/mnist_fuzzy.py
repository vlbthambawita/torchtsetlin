"""MNIST with a Fuzzy-Pattern Tsetlin machine: 20 clauses per class instead of thousands.

A fuzzy clause votes ``max(0, max_failed_literals - failed)``, so a clause with many literals
still votes when a few of them fail. The settings below are those of Tsetlin.jl's MNIST example.

Run:  python examples/mnist_fuzzy.py                    # 20 clauses per class
      python examples/mnist_fuzzy.py --clauses 200 --T 28 --s 200 --max-failed 8 --max-included 16
"""

import argparse

import torch

import torchtsetlin as tt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data")
    ap.add_argument("--clauses", type=int, default=20, help="clauses per class")
    ap.add_argument("--T", type=float, default=16)
    ap.add_argument("--s", type=float, default=800.0, help="only used to forget in clauses that do not match")
    ap.add_argument("--max-failed", type=int, default=75, help="a clause votes this minus its failed literals")
    ap.add_argument("--max-included", type=int, default=150, help="no inclusion steps at this many literals")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tt.seed_everything(0)
    x_train, y_train = tt.datasets.load_mnist_boolean(args.root, train=True, threshold=0.3, device=args.device, flatten=True)
    x_test, y_test = tt.datasets.load_mnist_boolean(args.root, train=False, threshold=0.3, device=args.device, flatten=True)

    model = tt.FuzzyTsetlinMachine(
        784, 10, n_clauses=args.clauses, T=args.T, s=args.s,
        max_failed_literals=args.max_failed, max_included_literals=args.max_included,
    )
    trainer = tt.Trainer(model, device=args.device, batch_size=args.batch_size, callbacks=[tt.StateSummaryLogger()])
    trainer.fit((x_train, y_train), epochs=args.epochs, val_data=(x_test, y_test))
    votes = trainer.predict((x_test, y_test), return_votes=True)
    print(tt.metrics.classification_report(votes, y_test))

    # One clause on one test image: which of its literals hold, which fail, and its vote.
    info = model.explain_clause(x_test[0], clause=0)
    print(f"clause 0 (class {info['class']}): {len(info['satisfied'])} literals hold, "
          f"{len(info['failed'])} fail, output {info['output']} of {args.max_failed}")


if __name__ == "__main__":
    main()
