"""Explanations of test predictions from clause activations, uncoupled against coupled.

    python code/explain.py [--only <part of a pair name>] [--device cuda:0] [--examples 8]

For each pair of settings below, the uncoupled and the coupled model are trained here (models are
not stored by run.py), then for a fixed set of test examples the script writes

    results/explain/<pair>.md    per example and model: class sums, the clauses that fired for the
                                 predicted class and how they voted, the strongest of them as rules
    figures/explain/<pair>.png   per example: the input and, per model, the activation map of the
                                 prediction (literals of the firing clauses that vote for it)

Activation map of a prediction (the library's ``interpret.local_feature_importance``): for every
literal, the number of firing positive-polarity clauses of the predicted class that include it.
Shown per pixel as (pixel must be on) minus (pixel must be off), summed over the channels.
"""
import argparse
import os
import sys
from pathlib import Path

import torch

os.environ.setdefault("ISING_WANDB", "0")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "diff_tm" / "code"))
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import ijobs as J  # noqa: E402
import run as R  # noqa: E402

from torchtsetlin import interpret  # noqa: E402

# name -> (path, dataset, settings shared by both models, (coupling, strength))
PAIRS = {
    "A_mnist_T10_s10": ("A", "mnist", dict(T=10, s=10.0), ("diversity", 0.1)),
    "A_mnist_T25_s10": ("A", "mnist", dict(), ("diversity", 0.1)),
    "A_fmnist": ("A", "fmnist", dict(), ("diversity", 0.1)),
    "B_mnist": ("B", "mnist", dict(), ("diversity", 0.1)),
    "B_fmnist": ("B", "fmnist", dict(), ("diversity", 0.1)),
    "B_cifar10": ("B", "cifar10", dict(), ("diversity", 1.0)),
}
CLASSES = {"fmnist": ["T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"],
           "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]}


def names(geom):
    ch, H, W = geom
    return [(f"c{c}_" if ch > 1 else "") + f"p{r}_{k}" for c in range(ch) for r in range(H) for k in range(W)]


def short(expr, n=8):
    parts = expr.split(" AND ")
    return expr if len(parts) <= n else " AND ".join(parts[:n]) + f" AND ... ({len(parts)} literals)"


@torch.no_grad()
def describe(lib, x, geom):
    """Votes, fired clauses and the activation map of the prediction for one example."""
    xb = x.unsqueeze(0)
    votes = lib(xb)[0]
    pred = int(votes.argmax())
    fires = lib.evaluate_clauses(xb)[0] > 0
    per = lib.n_clauses_total // lib.n_classes
    mine = fires[pred * per:(pred + 1) * per]
    half = (per + 1) // 2
    imp = interpret.local_feature_importance(lib, xb, normalize=False)[0]
    F = imp.shape[0] // 2
    ch, H, W = geom
    amap = (imp[:F] - imp[F:]).reshape(ch, H, W).sum(0)
    ex = interpret.explain(lib, x, feature_names=names(geom), max_clauses=3)
    return dict(pred=pred, votes=[int(v) for v in votes.tolist()], fired_total=int(fires.sum()), fired_for=int(mine[:half].sum()),
                fired_against=int(mine[half:].sum()), on=int((imp[:F] > 0).sum()), off=int((imp[F:] > 0).sum()), map=amap.cpu(),
                rules=[(m.clause, m.weight, short(m.expression)) for m in ex.matched])


def figure(path, title, shown, labels, geom, raw=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("evidence", ["#257de0", "#efefef", "#d9483b"])      # diverging, neutral midpoint
    n = len(shown)
    fig, axes = plt.subplots(n, 3, figsize=(7.2, 2.3 * n + 0.8), squeeze=False)
    last = None
    for r, e in enumerate(shown):
        ax = axes[r][0]
        ax.imshow(e["image"], cmap="gray_r" if e["image"].ndim == 2 else None, interpolation="nearest")
        ax.set_title(f"test {e['index']}: {labels[e['y']]}", fontsize=9)
        for c, key in ((1, "uncoupled"), (2, "coupled")):
            d = e[key]
            v = max(1.0, float(d["map"].abs().max()))
            last = axes[r][c].imshow(d["map"], cmap=cmap, vmin=-v, vmax=v, interpolation="nearest")
            ok = "correct" if d["pred"] == e["y"] else "wrong"
            axes[r][c].set_title(f"{key}: {labels[d['pred']]} ({ok})\n{d['fired_for']} clauses for, {d['fired_against']} against", fontsize=8)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    cb = fig.colorbar(last, ax=axes, orientation="horizontal", fraction=0.012, pad=0.015, aspect=60, ticks=[])
    cb.set_label("firing clauses of the predicted class need the pixel:   off (blue)   |   not used (gray)   |   on (red)   (scaled per panel)", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--examples", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device(a.device)
    out_dir, tmp = J.PROG / "results" / "explain", J.PROG / "results" / "explain" / "runs"
    tmp.mkdir(parents=True, exist_ok=True)
    for name, (path, ds, kw, (kind, strength)) in PAIRS.items():
        if a.only not in name:
            continue
        geom = J.GEOM[ds]
        d = D.load(ds, val=True)
        xte, yte = torch.as_tensor(d["x_test"]).to(dev), torch.as_tensor(d["y_test"]).to(dev)
        labels = CLASSES.get(ds, [str(k) for k in range(10)])
        models, acc = {}, {}
        for key, job in (("uncoupled", J.job("explain", path, ds, **kw)), ("coupled", J.job("explain", path, ds, kind, strength, **kw))):
            print(f"== {name}: training the {key} model ({job['tag']})", flush=True)
            models[key] = R.train(job, dev, tmp / f"{job['tag']}.json")
            acc[key] = R.accuracy(models[key], xte, yte)
        pred = {k: torch.cat([m.predict(xte[i:i + 2000]) for i in range(0, len(yte), 2000)]) for k, m in models.items()}
        differ = torch.nonzero(pred["uncoupled"] != pred["coupled"]).flatten().tolist()
        chosen = list(range(a.examples - 2)) + [i for i in differ if i >= a.examples - 2][:2]     # the first test examples, then two disagreements
        ch, H, W = geom
        raw = None
        if ds == "cifar10":
            raw = D._cifar_reference().load_raw()["x_test"]
        shown, L = [], [f"# Explanations of test predictions: {name}", "",
                        f"{ds}, {J.TM[ds]['clauses'] if path == 'A' else J.DIFF[ds]['clauses']} clauses per class, path {path}, 30 epochs, seed 0. "
                        f"Coupled: {kind} at strength {strength:g}. Test accuracy at the last epoch: uncoupled {acc['uncoupled']:.2f} %, "
                        f"coupled {acc['coupled']:.2f} %; they disagree on {len(differ)} of {len(yte)} test examples. "
                        "The last two examples below are the first two disagreements.", "",
                        "Class sums are listed in class order. A clause votes for its class (positive polarity) or against it "
                        f"(negative polarity). Literal names: `p<row>_<column>`{' with a channel prefix' if ch > 1 else ''}; `NOT` means the bit must be off. "
                        f"Figure: `figures/explain/{name}.png`.", ""]
        for i in chosen:
            e = dict(index=i, y=int(yte[i]),
                     image=(raw[i] if raw is not None else xte[i].reshape(ch, H, W)[0].float().cpu().numpy()))
            L += [f"## Test example {i}, true class: {labels[e['y']]}", ""]
            for key in ("uncoupled", "coupled"):
                dsc = describe(models[key], xte[i], geom)
                e[key] = dsc
                L += [f"**{key}** predicts **{labels[dsc['pred']]}** ({'correct' if dsc['pred'] == e['y'] else 'wrong'}). Class sums: {dsc['votes']}. "
                      f"{dsc['fired_total']} clauses fire in total; for the predicted class {dsc['fired_for']} vote for it and {dsc['fired_against']} against. "
                      f"The clauses voting for it rest on {dsc['on']} bits that are on and {dsc['off']} bits that are off.", ""]
                L += [f"- clause {c} ({w:+g}): `IF {expr}`" for c, w, expr in dsc["rules"]] + [""]
            shown.append(e)
        (out_dir / f"{name}.md").write_text("\n".join(L) + "\n")
        figure(J.PROG / "figures" / "explain" / f"{name}.png",
               f"{name}: activation maps of test predictions, uncoupled vs coupled ({kind} {strength:g})", shown, labels, geom)
        print(f"{name}: test accuracy uncoupled {acc['uncoupled']:.2f}, coupled {acc['coupled']:.2f}; {len(differ)} disagreements; "
              f"results/explain/{name}.md, figures/explain/{name}.png", flush=True)


if __name__ == "__main__":
    main()
