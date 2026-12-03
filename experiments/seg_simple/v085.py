"""Simple segmentation Tsetlin machine on Kvasir-SEG with the torchtsetlin >= 0.8.5 tools (phase ``v085``).

The model is the one of ``simple_train.py`` and of the main cell ``n400.k3`` (64 px, patch 3, 400 clauses per
class, 8 position bits per axis, weighted clauses), trained through ``tt.Trainer`` instead of a hand loop:

* custom metrics ``polyp_iou`` / ``polyp_dice`` evaluated with the built-in ones; since 0.8.5 they see only the
  pixels the built-in metrics score (issue #50), and early stopping / checkpointing can monitor them;
* ``tt.data.load_segmentation_boolean`` builds the Boolean planes (reads every sample once since 0.8.5, #37);
* the rules of the best clauses are written with the position names that 0.8.5 prints correctly for a
  compact ``position_encoding=8`` (#44), next to the region each clause decodes to.

Arms (``--arm``):

    base       the reference model
    aug        a fresh random symmetry of the square (4 rotations x flip) per image and epoch, joint on image and mask
    band       training masks with the 1-pixel boundary band set to ``ignore_index`` (no feedback on edge pixels)
    aug_band   both

    python v085.py --arm base --seed 0 --device cuda:0          one run
    python v085.py --list                                        the job list (tags)
    python v085.py --smoke --device cuda:0                       2 epochs of every arm, nothing recorded

Each run writes ``results/v085/<tag>.json`` (config, history, best epoch, validation and test metrics at the best
epoch) and ``results/v085/<tag>.rules.txt``; the best model goes to ``models/v085/<tag>.pt``. A finished run is
skipped, so the runners can be restarted. Reported numbers come from these JSON records only.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

import torchtsetlin as tt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "v085"
MODELS = HERE / "models" / "v085"
IGNORE = 255

ARMS = {
    "base": dict(aug=False, band=0),
    "aug": dict(aug=True, band=0),
    "band": dict(aug=False, band=1),
    "aug_band": dict(aug=True, band=1),
}
SEEDS = (0, 1, 2)
CONFIG = dict(size=64, clauses=400, T=80, s=10.0, patch=3, position_bits=8, n_states=100, weighted=True,
              patches_per_commit=128, batch=8, enc_bits=4, max_epochs=300, patience=30, monitor="val_mean_iou")


def jobs():
    """Every (arm, seed), seed-major so that each arm gets its first seed early."""
    return [(arm, seed) for seed in SEEDS for arm in ARMS]


def tag_of(arm, seed):
    return f"v085.{arm}.n{CONFIG['clauses']}.k{CONFIG['patch']}.px{CONFIG['size']}__s{seed}"


# --------------------------------------------------------------------------- data
class KvasirPairs(torch.utils.data.Dataset):
    """uint8 ``(3, S, S)`` images and ``(1, S, S)`` masks of one split from the image cache."""

    def __init__(self, d, split):
        idx = d["split"][split]
        self.x, self.y = d["x"][idx], d["y"][idx]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i].unsqueeze(0)


def boolean_split(d, split):
    """Boolean planes ``(N, 3 * enc_bits, S, S)`` and labels ``(N, S, S)``: 4-level colour thermometer."""
    x, y = tt.data.load_segmentation_boolean(KvasirPairs(d, split), n_bits=CONFIG["enc_bits"])
    return x.bool(), y


def boundary_band(y, width):
    """Pixels with a pixel of the other class within ``width`` (Chebyshev) pixels."""
    f, k = y.float().unsqueeze(1), 2 * width + 1
    mx = torch.nn.functional.max_pool2d(f, k, stride=1, padding=width)
    mn = -torch.nn.functional.max_pool2d(-f, k, stride=1, padding=width)
    return (mx != mn).squeeze(1)


class TrainSet(torch.utils.data.Dataset):
    """Encoded training images; ``aug`` draws one symmetry per access, the same for planes and mask.

    The colour encoding is per pixel, so transforming the encoded planes equals encoding the transformed
    image. The DataLoader reads every sample once per epoch, so each epoch sees a fresh draw.
    """

    def __init__(self, x, y, aug, seed):
        self.x, self.y, self.aug = x, y, aug
        self.gen = torch.Generator().manual_seed(10_000 + seed)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        if self.aug:
            k = int(torch.randint(0, 8, (1,), generator=self.gen))
            x, y = torch.rot90(x, k % 4, (-2, -1)), torch.rot90(y, k % 4, (-2, -1))
            if k >= 4:
                x, y = x.flip(-1), y.flip(-1)
        return x, y


# --------------------------------------------------------------------------- metrics (flat (N,) labels)
def polyp_iou(pred, y):
    p, t = pred == 1, y == 1
    union = (p | t).sum()
    return float((p & t).sum() / union) if union else float("nan")


def polyp_dice(pred, y):
    p, t = pred == 1, y == 1
    den = p.sum() + t.sum()
    return float(2 * (p & t).sum() / den) if den else float("nan")


# --------------------------------------------------------------------------- rules
def write_rules(model, path, top=15):
    """Top positive clauses of each class by weight, with the decoded position region."""
    C = model.n_clauses
    w = model.weights.cpu()
    lines = [f"# {model.__class__.__name__}: {C} clauses per class, top {top} positive clauses per class by weight",
             "# position names are the bounds the encoder uses (torchtsetlin >= 0.8.5, issue #44)", ""]
    for cls, name in enumerate(("background", "polyp")):
        lines.append(f"## class {cls} ({name})")
        sel = list(range(cls * C, cls * C + C // 2))  # first half of a class's clauses votes for it
        for j in sorted(sel, key=lambda j: -int(w[j]))[:top]:
            reg = model.clause_region(j)
            lines.append(f"weight {int(w[j]):5d}  rows {reg['y']}  cols {reg['x']}  :  {model.clause_expression(j)}")
        lines.append("")
    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- one run
def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return None


def run(arm, seed, device, data, smoke=False):
    cfg = {**CONFIG, **ARMS[arm], "arm": arm, "seed": seed}
    tag = tag_of(arm, seed)
    rec_path = OUT / f"{tag}.json"
    if not smoke and rec_path.exists():
        print(f"[skip] {tag}: done", flush=True)
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    (x_tr, y_tr), val, test = data
    if cfg["band"]:
        y_tr = torch.where(boundary_band(y_tr, cfg["band"]), torch.full_like(y_tr, IGNORE), y_tr)
    train = torch.utils.data.DataLoader(TrainSet(x_tr, y_tr, cfg["aug"], seed), batch_size=cfg["batch"],
                                        shuffle=True, generator=torch.Generator().manual_seed(seed))

    model = tt.SegmentationTsetlinMachine(
        2, n_clauses=cfg["clauses"], T=cfg["T"], s=cfg["s"], patch_size=cfg["patch"],
        position_encoding=cfg["position_bits"], weighted=cfg["weighted"], n_states=cfg["n_states"],
        patches_per_commit=cfg["patches_per_commit"], ignore_index=IGNORE if cfg["band"] else None,
    ).to(device)
    model.class_names = ["background", "polyp"]  # read by the Trainer for the iou_<name> keys
    MODELS.mkdir(parents=True, exist_ok=True)
    ckpt = MODELS / (f"{tag}.pt" if not smoke else f"smoke_{arm}.pt")
    stopper = tt.EarlyStopping(monitor=cfg["monitor"], patience=cfg["patience"], mode="max")
    trainer = tt.Trainer(model, device=device, batch_size=cfg["batch"], eval_batch_size=32,
                         metrics={"polyp_iou": polyp_iou, "polyp_dice": polyp_dice},
                         callbacks=[stopper, tt.ModelCheckpoint(str(ckpt), monitor=cfg["monitor"], mode="max")],
                         verbose=True)
    epochs = 2 if smoke else cfg["max_epochs"]
    print(f"[run] {tag} on {device}: {cfg}", flush=True)
    t0 = time.time()
    hist = trainer.fit(train, epochs=epochs, val_data=val)
    train_s = time.time() - t0
    # EarlyStopping restored the best model; score it once more on validation and on test.
    val_best = trainer.evaluate(val, prefix="val_")
    test_best = trainer.evaluate(test, prefix="test_")
    print(f"[done] {tag}: best epoch {stopper.best_epoch + 1}, {cfg['monitor']} {stopper.best:.4f}, "
          f"test mIoU {test_best['test_mean_iou']:.4f}, test polyp Dice {test_best['test_polyp_dice']:.4f}, "
          f"{train_s / 60:.1f} min", flush=True)
    if smoke:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    write_rules(model, OUT / f"{tag}.rules.txt")
    rec = {
        "tag": tag, "phase": "v085", "config": cfg,
        "best_epoch": stopper.best_epoch + 1, "epochs_run": len(hist.epochs),
        "val": val_best, "test": test_best, "history": hist.epochs,
        "train_seconds": train_s, "seconds_per_epoch": train_s / max(len(hist.epochs), 1),
        "included_literals_mean": model.state_summary()["included_literals_mean"],
        "env": {"torchtsetlin": tt.__version__, "torch": torch.__version__, "python": platform.python_version(),
                "device": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else "cpu",
                "git_commit": git_commit(), "host": platform.node()},
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    tmp = rec_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, rec_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--slot", type=int, help="runner slot: run every job i with i %% n_slots == slot")
    ap.add_argument("--n-slots", type=int, default=3)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.list:
        for i, (arm, seed) in enumerate(jobs()):
            done = (OUT / f"{tag_of(arm, seed)}.json").exists()
            print(f"{i:2d} slot {i % a.n_slots}  {tag_of(arm, seed)}  {'done' if done else ''}")
        return
    if tuple(int(v) for v in tt.__version__.split(".")[:3]) < (0, 8, 5):
        sys.exit(f"torchtsetlin {tt.__version__} is installed; this phase needs >= 0.8.5")
    cache = HERE / ".cache" / "data" / f"kvasir_{CONFIG['size']}.pt"
    if not cache.exists():
        sys.exit(f"{cache} is missing: run ./setup.sh (or python code/data.py) first")
    d = torch.load(cache, weights_only=False)
    data = (boolean_split(d, "train"), boolean_split(d, "val"), boolean_split(d, "test"))
    if a.smoke:
        for arm in ARMS:
            run(arm, 0, a.device, data, smoke=True)
    elif a.slot is not None:
        for i, (arm, seed) in enumerate(jobs()):
            if i % a.n_slots == a.slot:
                run(arm, seed, a.device, data)
    elif a.arm:
        run(a.arm, a.seed, a.device, data)
    else:
        ap.error("give --arm, --slot, --list or --smoke")


if __name__ == "__main__":
    main()
