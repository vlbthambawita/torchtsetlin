"""The 15 benchmarks of TM-MCAF (arXiv 2612.01468), downloaded on first use.

Loads each dataset with the paper's Booleanization and trains a weighted Tsetlin machine at
the paper's settings (Table 2: C, T, s per category; the paper does not say whether C counts
clauses per class or in total, here it is per class). The first run downloads about 200 MB
into --root; later runs read the cache.

This is a smoke test of the data pipeline, not a reproduction: the paper trains 10 epochs
and averages 10 seeds. Pass --epochs 10 for the paper's budget.

Run:  python examples/tm_mcaf_datasets.py [--datasets higgs imdb ...] [--epochs 1]
"""

import argparse

import torch

import torchtsetlin as tt

PAPER = {  # category: (C, T, s)
    "bayesian": (100, 1000, 1.0),
    "tabular": (100, 1000, 1.0),
    "image": (1000, 5000, 10.0),
    "text": (50, 1000, 1.0),
}


def datasets():
    """name -> (category, factory(train: bool))."""
    out = {}
    for net, targets in tt.datasets.BayesianNetworkDataset.PAPER_TARGETS.items():
        for t in targets:
            out[f"{net}:{t}"] = ("bayesian", lambda train, net=net, t=t, **kw: tt.datasets.BayesianNetworkDataset(net, t, train=train, **kw))
    for name, cls in (("higgs", tt.datasets.HIGGS), ("electricity", tt.datasets.Electricity),
                      ("magic", tt.datasets.MagicTelescope), ("phishing", tt.datasets.PhishingWebsites)):
        out[name] = ("tabular", lambda train, cls=cls, **kw: cls(train=train, **kw))
    for name in ("mnist", "fashion-mnist", "kmnist"):
        out[name] = ("image", lambda train, name=name, **kw: tt.datasets.BooleanImageDataset(name, train=train, flatten=True, **kw))
    out["imdb"] = ("text", lambda train, **kw: tt.datasets.IMDB(train=train, **kw))
    out["reuters"] = ("text", lambda train, **kw: tt.datasets.Reuters(train=train, **kw))
    return out


def main() -> None:
    table = datasets()
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(table), choices=list(table))
    ap.add_argument("--root", default=None, help="dataset root (default $TORCHTSETLIN_DATA or ./data)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--oversample", action="store_true", help="balance the training split, as the paper does")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tt.seed_everything(0)
    print(f"{'dataset':28s} {'train':>7s} {'test':>7s} {'bits':>6s} {'acc':>7s} {'literals/clause':>16s}")
    for name in args.datasets:
        category, make = table[name]
        train = make(True, root=args.root, download=True, oversample=args.oversample)
        test = make(False, root=args.root, download=True)
        C, T, s = PAPER[category]
        model = tt.TsetlinMachine(train.n_features, train.n_classes, C, T=T, s=s, weighted=True)
        trainer = tt.Trainer(model, device=args.device, batch_size=args.batch_size)
        trainer.fit(train.tensors(), epochs=args.epochs)
        acc = trainer.test(test.tensors())["test_accuracy"]
        size = model.include_count.float().mean().item()
        print(f"{name:28s} {len(train):7d} {len(test):7d} {train.n_features:6d} {acc:7.4f} {size:16.2f}")


if __name__ == "__main__":
    main()
