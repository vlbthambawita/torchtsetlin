"""The complete MNIST example: the Ising-coupled machine against TsetlinMachine and FuzzyTsetlinMachine.

    python code/full.py run [--only <part of a tag>] [--device cuda:0]     # runners share the list (lock files)
    python code/full.py list

Flat MNIST (pixel > 75), 5 000 training images held out for validation, batch 50, early stopping on
the validation accuracy, test accuracy read at the best validation epoch. Augmentation: a random
shift of up to 2 pixels in each direction (zero fill), drawn per example and batch; on the binary
image this equals shifting the grey image and thresholding again.

Models (all automata models of the library; "same settings" = clauses, T, s, batch, data, stopping):
    tm        TsetlinMachine                                             (reference, W&B key REF)
    ising     TsetlinMachine + the diversity coupling step after every batch (strength 0.1: the best
              setting of phases pilot / div)
    fuzzy     FuzzyTsetlinMachine at the same T and s                       (reference, REF)
    fuzzy-own FuzzyTsetlinMachine at its own setting from experiments/fuzzy_tm (reference, REF)

Per epoch: accuracy, clause statistics, how many clauses are in use and fire. Every 10 epochs (and
at epoch 1): the activation maps of fixed test examples, stored in results/full/maps/<tag>.npz and
logged to W&B as an image. W&B: project TM_ISING, group mnist_full; reference runs are named
``REF_...``, tagged ``REF`` and carry ``role = "REF"`` in their config.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "diff_tm" / "code"))
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import ijobs as J  # noqa: E402
import ising as I  # noqa: E402
import run as R  # noqa: E402

import torchtsetlin as tt  # noqa: E402
from torchtsetlin import interpret  # noqa: E402

OUT = J.PROG / "results" / "full"
GEOM = (1, 28, 28)
EARLY = dict(patience=30, min_epochs=30, max_epochs=300)
BATCH, SHIFT, MAP_EVERY, N_MAPS = 50, 2, 10, 8
COUPLING = ("diversity", 0.1)
# clauses per class -> settings. 200: the best T x s grid point of phase div. 2 000: the reference
# setting of experiments/diff_tm (not tuned for the coupling). fuzzy-own: experiments/fuzzy_tm.
SET = {200: dict(T=10, s=10.0, own=dict(T=28, s=200.0, L=16, LF=8)),
       2000: dict(T=50, s=10.0, own=dict(T=64, s=400.0, L=12, LF=4))}
MODELS = ("tm", "ising", "fuzzy", "fuzzy-own")


def jobs():
    out = []
    for n, seeds, augs in ((200, (0, 1, 2), (True, False)), (2000, (0,), (True,))):
        for seed in seeds:
            for aug in augs:
                for m in MODELS:
                    ref = m != "ising"
                    out.append(dict(tag=f"{'REF_' if ref else ''}{m}_mnist_c{n}{'_aug' if aug else ''}_s{seed}", model=m, role="REF" if ref else "ISING",
                                    clauses=n, seed=seed, aug=aug, T=SET[n]["T"], s=SET[n]["s"], own=SET[n]["own"]))
    return out


def shift(x, generator_device):
    """Random shift of up to SHIFT pixels (zero fill) of flat binary 28 x 28 images, (B, 784) bool."""
    B, p = x.shape[0], SHIFT
    img = x.reshape(B, 28, 28)
    pad = torch.zeros(B, 28 + 2 * p, 28 + 2 * p, dtype=x.dtype, device=x.device)
    pad[:, p:p + 28, p:p + 28] = img
    i = torch.randint(0, 2 * p + 1, (B, 1, 1), device=generator_device)
    j = torch.randint(0, 2 * p + 1, (B, 1, 1), device=generator_device)
    rows = (i + torch.arange(28, device=x.device).view(1, 28, 1)).expand(B, 28, 28)
    cols = (j + torch.arange(28, device=x.device).view(1, 1, 28)).expand(B, 28, 28)
    return pad[torch.arange(B, device=x.device).view(B, 1, 1), rows, cols].reshape(B, -1)


def build(job, F, K, dev):
    if job["model"] in ("tm", "ising"):
        return tt.TsetlinMachine(F, K, job["clauses"], T=job["T"], s=job["s"]).to(dev)
    if job["model"] == "fuzzy":
        o = job["own"]                                           # the same T and s; the fuzzy-only settings from its own
        return tt.FuzzyTsetlinMachine(F, K, job["clauses"], T=job["T"], s=job["s"], max_failed_literals=o["LF"], max_included_literals=o["L"]).to(dev)
    o = job["own"]
    return tt.FuzzyTsetlinMachine(F, K, job["clauses"], T=o["T"], s=o["s"], max_failed_literals=o["LF"], max_included_literals=o["L"]).to(dev)


@torch.no_grad()
def evaluate(model, x, y, batch=1000):
    """Accuracy (%), mean number of firing clauses per example, share of clauses that fire at least once."""
    ok, fired_sum = 0, 0.0
    ever = torch.zeros(model.n_clauses_total, dtype=torch.bool, device=x.device)
    for i in range(0, len(y), batch):
        xb = x[i:i + batch]
        ok += int((model.predict(xb) == y[i:i + batch]).sum())
        f = model.evaluate_clauses(xb) > 0
        fired_sum += float(f.sum())
        ever |= f.any(dim=0)
    return 100 * ok / len(y), fired_sum / len(y), float(ever.float().mean())


@torch.no_grad()
def activation_maps(model, x):
    """(n, 28, 28): per pixel, firing positive clauses of the predicted class that need it on, minus off."""
    imp = interpret.local_feature_importance(model, x, normalize=False)
    F = imp.shape[1] // 2
    return (imp[:, :F] - imp[:, F:]).reshape(-1, 28, 28).cpu().numpy(), model.predict(x).cpu().numpy()


def map_figure(images, maps, preds, labels, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("evidence", ["#257de0", "#efefef", "#d9483b"])
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 3.5), squeeze=False)
    for k in range(n):
        axes[0][k].imshow(images[k], cmap="gray_r", interpolation="nearest")
        axes[0][k].set_title(f"true {labels[k]}", fontsize=8)
        v = max(1.0, float(np.abs(maps[k]).max()))
        axes[1][k].imshow(maps[k], cmap=cmap, vmin=-v, vmax=v, interpolation="nearest")
        axes[1][k].set_title(f"predicted {preds[k]}", fontsize=8, color="black")
        for ax in (axes[0][k], axes[1][k]):
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title + "   (red: pixel must be on, blue: must be off, gray: not used)", fontsize=8)
    fig.tight_layout()
    return fig


def train(job, dev, out):
    d = D.load("mnist", val=True)
    t = lambda k: torch.as_tensor(d[k]).to(dev)  # noqa: E731
    xtr, ytr, xva, yva, xte, yte = t("x_train"), t("y_train"), t("x_val"), t("y_val"), t("x_test"), t("y_test")
    K, F = 10, xtr.shape[1]
    torch.manual_seed(job["seed"])
    model = build(job, F, K, dev)
    gen = torch.Generator().manual_seed(job["seed"])
    hp = dict({k: v for k, v in job.items() if k != "tag"}, dataset="mnist", batch=BATCH, early=EARLY, shift=SHIFT if job["aug"] else 0,
              coupling=COUPLING if job["model"] == "ising" else None, n_train=len(ytr))
    rec = dict(tag=job["tag"], hp=hp, env=R.environment(dev), status="running", curve=[], started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    wb = None
    if os.environ.get("ISING_WANDB", "1") != "0":
        try:
            import wandb
            os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
            (J.PROG / ".cache").mkdir(exist_ok=True)
            wb = wandb.init(entity="simulamet_mlc", project="TM_ISING", id=f"ising-full-{job['tag']}", name=job["tag"], group="mnist_full",
                            job_type=job["role"], tags=[job["role"], job["model"], f"c{job['clauses']}", "aug" if job["aug"] else "noaug"],
                            config=dict(hp, env=rec["env"]), resume="allow", dir=str(J.PROG / ".cache"),
                            settings=wandb.Settings(init_timeout=180, console="off"))
            wb.define_metric("epoch")
            wb.define_metric("*", step_metric="epoch")
        except Exception as e:
            print(f"[wandb] off for this run: {type(e).__name__}: {e}", flush=True)
    xmap, ymap = xte[:N_MAPS], yte[:N_MAPS].cpu().numpy()
    images = xmap.reshape(-1, 28, 28).float().cpu().numpy()
    maps, n_tr, stop, t_all = {}, len(ytr), None, time.time()
    for epoch in range(1, EARLY["max_epochs"] + 1):
        model.train()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.time()
        perm = torch.randperm(n_tr, generator=gen).to(dev)
        correct = torch.zeros((), device=dev)
        for i in range(0, n_tr, BATCH):
            idx = perm[i:i + BATCH]
            xb = shift(xtr[idx], dev) if job["aug"] else xtr[idx]
            votes = model.update(xb, ytr[idx])
            if job["model"] == "ising":
                I.coupling_step(model, COUPLING[0], COUPLING[1], GEOM)
            correct += (votes.argmax(1) == ytr[idx]).sum()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_s = time.time() - t0
        model.eval()
        val, fired, ever = evaluate(model, xva, yva)
        test, _, _ = evaluate(model, xte, yte)
        mask = model.ta_state >= model.n_states
        st = I.clause_stats(mask, GEOM, K)
        length = mask.sum(dim=1)
        row = dict(epoch=epoch, train_acc_running=100 * float(correct) / n_tr, val_acc=val, test_acc=test, train_s=train_s,
                   clauses_total=int(mask.shape[0]), clauses_in_use=int((length > 0).sum()), frac_clauses_firing=ever,
                   firing_clauses_per_example=fired, literals_total=int(length.sum()), max_clause_len=int(length.max()), **st)
        rec["curve"].append(row)
        log = dict(row)
        if epoch == 1 or epoch % MAP_EVERY == 0:
            m, p = activation_maps(model, xmap)
            maps[epoch] = (m, p)
            if wb is not None:
                try:
                    import matplotlib.pyplot as plt
                    import wandb
                    fig = map_figure(images, m, p, ymap, f"{job['tag']}, epoch {epoch}")
                    log["activation_maps"] = wandb.Image(fig)
                    plt.close(fig)
                except Exception as e:
                    print(f"[wandb] image failed: {e}", flush=True)
        if wb is not None:
            try:
                wb.log(log)
            except Exception as e:
                print(f"[wandb] log failed: {e}", flush=True)
                wb = None
        print(f"[{job['tag']}] epoch {epoch:3d} train {row['train_acc_running']:6.2f} val {val:6.2f} test {test:6.2f} | len {st['mean_clause_len']:.1f} "
              f"in use {row['clauses_in_use']} firing/example {fired:.1f} | {train_s:.1f}s", flush=True)
        best = max(rec["curve"], key=lambda r: r["val_acc"])
        if epoch >= EARLY["min_epochs"] and epoch - best["epoch"] >= EARLY["patience"]:
            stop = "patience"
            break
        if R.STOP.exists():
            raise KeyboardInterrupt
    best = max(rec["curve"], key=lambda r: r["val_acc"])
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "maps" / f"{job['tag']}.npz", images=images, labels=ymap, epochs=np.array(sorted(maps)),
                        maps=np.stack([maps[e][0] for e in sorted(maps)]), preds=np.stack([maps[e][1] for e in sorted(maps)]))
    rec.update(status="done", finished=time.strftime("%Y-%m-%dT%H:%M:%S"), stop=stop or "max epochs", epochs_run=rec["curve"][-1]["epoch"],
               hours=(time.time() - t_all) / 3600, train_s_per_epoch_mean=float(np.mean([r["train_s"] for r in rec["curve"]])),
               at_best={k: v for k, v in best.items() if k != "train_s"}, last={k: v for k, v in rec["curve"][-1].items() if k != "train_s"})
    R.write(rec, out)
    if wb is not None:
        try:
            wb.summary.update({f"best/{k}": v for k, v in rec["at_best"].items()})
            wb.summary.update(dict(stop=rec["stop"], epochs_run=rec["epochs_run"], hours=rec["hours"]))
            wb.finish()
        except Exception as e:
            print(f"[wandb] finish failed: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "list"])
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    todo = [j for j in jobs() if a.only in j["tag"]]
    if a.cmd == "list":
        print("\n".join(j["tag"] for j in todo))
        return
    dev = torch.device(a.device)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    done = failed = 0
    for job in todo:
        if R.STOP.exists():
            break
        out, lock = OUT / "runs" / f"{job['tag']}.json", OUT / "runs" / f"{job['tag']}.lock"
        try:
            if json.loads(out.read_text()).get("status") == "done":
                continue
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if not R.claim(lock):
            continue
        print(f"== {job['tag']}", flush=True)
        try:
            train(job, dev, out)
            done += 1
        except KeyboardInterrupt:
            break
        except Exception as e:
            failed += 1
            print(f"[{job['tag']}] FAILED: {type(e).__name__}: {e}", flush=True)
        finally:
            lock.unlink(missing_ok=True)
    print(f"full: {done} done, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
