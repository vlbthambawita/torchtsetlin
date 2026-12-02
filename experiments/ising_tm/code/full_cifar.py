"""The complete CIFAR-10 example: the Ising-coupled machine against TsetlinMachine and FuzzyTsetlinMachine.

    python code/full_cifar.py run [--only <part of a tag>] [--device cuda:0]   # runners share the list (lock files)
    python code/full_cifar.py list
    python code/full_cifar.py report                                           # REPORT_cifar_full.md, figures/full_cifar/

Flat CIFAR-10 on the 3-level colour thermometer (9 216 features), 45 000 / 5 000 / 10 000, batch 64:
the data and the reference setting of experiments/cifar10_batch_clauses and cifar10_fuzzy
(TsetlinMachine: T = 25 per 1 000 clauses per class, s 10, soft literal budget 32).
Augmentation: random crop after zero padding 4 and horizontal flip of the raw image, encoded again
per batch. Early stopping: any improvement of the validation accuracy restarts the patience of 75
epochs; test accuracy is read at the best validation epoch.

Models, all with the same clauses, T, batch, data and stopping rule:
    tm        TsetlinMachine                                               (reference, W&B key REF)
    ising     TsetlinMachine + the diversity coupling step after every batch (strength 0.1)
    fuzzy     FuzzyTsetlinMachine at the same T and s (tolerance 4, literal limit 32)  (REF)
    fuzzy-own FuzzyTsetlinMachine at its best flat CIFAR-10 setting, s 400           (REF)

Every 20 epochs (and at epoch 1): the activation maps of the predictions for fixed test images, in
results/full_cifar/maps/<tag>.npz and in W&B (``activation_maps``). A checkpoint every 10 epochs
(models/, removed when the run is done): an interrupted run continues from it.
W&B: project TM_ISING, group cifar_full; reference runs are named ``REF_...``, tagged ``REF``.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "diff_tm" / "code"))
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import full as FM  # noqa: E402  (evaluate)
import ijobs as J  # noqa: E402
import ising as I  # noqa: E402
import run as R  # noqa: E402

import torchtsetlin as tt  # noqa: E402
from torchtsetlin import interpret  # noqa: E402

OUT = J.PROG / "results" / "full_cifar"
GEOM = (9, 32, 32)
EARLY = dict(patience=75, min_epochs=75, max_epochs=2000, time_cap_h=240.0)
BATCH, MAP_EVERY, N_MAPS, CKPT_EVERY = 64, 20, 8, 10
COUPLING = ("diversity", 0.1)
BUDGET, FUZZY_LF, FUZZY_OWN_S = 32, 4, 400.0
MODELS = ("tm", "ising", "fuzzy", "fuzzy-own")
SIZES = ((1000, (True,)), (2000, (True, False)), (4000, (True,)))       # clauses per class, augmentation arms
# FuzzyTsetlinMachine at s 10 needs about 27 GiB per 1 000 clauses per class on this input (measured on a
# 3090: 13.8 GiB at 500, out of memory at 1 000; LIBRARY_GAPS LG-1), so it is left out above this size.
FUZZY_SAME_S_MAX = 2000
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
NAME = {"tm": "TsetlinMachine (REF)", "ising": "Ising-coupled (diversity 0.1)", "fuzzy": "FuzzyTsetlinMachine, same T and s (REF)",
        "fuzzy-own": "FuzzyTsetlinMachine, s 400 (REF)"}
if os.environ.get("ISING_TINY") == "1":                                  # a dry run of the whole script in a minute
    SIZES, EARLY, MAP_EVERY, CKPT_EVERY = ((20, (True, False)),), dict(patience=2, min_epochs=3, max_epochs=6, time_cap_h=1.0), 2, 2
    OUT = J.PROG / "results" / "smoke" / "full_cifar"


def jobs():
    out = []
    for n, augs in SIZES:
        for aug in augs:
            for m in MODELS:
                if m == "fuzzy" and n > FUZZY_SAME_S_MAX:
                    continue
                ref = m != "ising"
                out.append(dict(tag=f"{'REF_' if ref else ''}{m}_cifar10_c{n}{'_aug' if aug else ''}_s0", model=m, role="REF" if ref else "ISING",
                                clauses=n, seed=0, aug=aug, T=max(2, round(25 * n / 1000)), s=10.0))
    return out


def build(job, F, K, dev):
    if job["model"] in ("tm", "ising"):
        return tt.TsetlinMachine(F, K, job["clauses"], T=job["T"], s=job["s"], max_included_literals=BUDGET).to(dev)
    s = job["s"] if job["model"] == "fuzzy" else FUZZY_OWN_S
    return tt.FuzzyTsetlinMachine(F, K, job["clauses"], T=job["T"], s=s, max_failed_literals=FUZZY_LF, max_included_literals=BUDGET).to(dev)


@torch.no_grad()
def activation_maps(model, x):
    """(n, 32, 32): firing positive clauses of the predicted class that need a bit of the pixel on, minus off,
    summed over the 9 thermometer channels."""
    imp = interpret.local_feature_importance(model, x, normalize=False)
    F = imp.shape[1] // 2
    return (imp[:, :F] - imp[:, F:]).reshape(-1, *GEOM).sum(1).cpu().numpy(), model.predict(x).cpu().numpy()


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("evidence", ["#257de0", "#efefef", "#d9483b"])      # diverging, neutral midpoint


def map_figure(images, maps, preds, labels, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.7), squeeze=False)
    for k in range(n):
        axes[0][k].imshow(images[k], interpolation="nearest")
        axes[0][k].set_title(f"true: {CLASSES[labels[k]]}", fontsize=8)
        v = max(1.0, float(np.abs(maps[k]).max()))
        axes[1][k].imshow(maps[k], cmap=_cmap(), vmin=-v, vmax=v, interpolation="nearest")
        axes[1][k].set_title(f"{CLASSES[preds[k]]} ({'correct' if preds[k] == labels[k] else 'wrong'})", fontsize=8)
        for ax in (axes[0][k], axes[1][k]):
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title + "   (red: bits of the pixel must be on, blue: off, gray: not used)", fontsize=8)
    fig.tight_layout()
    return fig


def train(job, dev, out):
    d = D.load("cifar10", val=True)
    t = lambda k: torch.as_tensor(d[k]).to(dev)  # noqa: E731
    xtr, ytr, xva, yva, xte, yte = t("x_train"), t("y_train"), t("x_val"), t("y_val"), t("x_test"), t("y_test")
    n_sub = int(os.environ.get("ISING_SUBSET", "0"))
    if n_sub:
        xtr, ytr = xtr[:n_sub], ytr[:n_sub]
    K, F = 10, xtr.shape[1]
    raw = None
    if job["aug"]:
        raw = torch.as_tensor(D.cifar_raw_train()[:len(ytr)]).to(dev)
        assert torch.equal(D.therm_flat(raw[:256]), xtr[:256]), "the thermometer on the device does not give the stored bits"
    raw_test = D._cifar_reference().load_raw()["x_test"][:N_MAPS]
    torch.manual_seed(job["seed"])
    model = build(job, F, K, dev)
    gen = torch.Generator().manual_seed(job["seed"])
    hp = dict({k: v for k, v in job.items() if k != "tag"}, dataset="cifar10", encoding="therm3", batch=BATCH, early=EARLY, budget=BUDGET,
              fuzzy_LF=FUZZY_LF, fuzzy_own_s=FUZZY_OWN_S, coupling=COUPLING if job["model"] == "ising" else None, n_train=len(ytr))
    rec = dict(tag=job["tag"], hp=hp, env=R.environment(dev), status="running", curve=[], started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    ckpt = J.PROG / "models" / f"{job['tag']}.pt"
    maps, first, elapsed = {}, 1, 0.0
    if ckpt.exists():                                                # continue an interrupted run
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        gen.set_state(ck["gen"].cpu())
        rec["curve"], maps, first, elapsed = ck["curve"], ck["maps"], ck["epoch"] + 1, ck["elapsed"]
        rec["resumed_at"] = ck.get("resumed_at", []) + [ck["epoch"]]
        del ck
        print(f"[{job['tag']}] continuing after epoch {first - 1}", flush=True)
    wb = None
    if os.environ.get("ISING_WANDB", "1") != "0":
        try:
            import wandb
            os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
            (J.PROG / ".cache").mkdir(exist_ok=True)
            wb = wandb.init(entity="simulamet_mlc", project="TM_ISING", id=f"ising-cifar-{job['tag']}", name=job["tag"], group="cifar_full",
                            job_type=job["role"], tags=[job["role"], job["model"], f"c{job['clauses']}", "aug" if job["aug"] else "noaug"],
                            config=dict(hp, env=rec["env"]), resume="allow", dir=str(J.PROG / ".cache"),
                            settings=wandb.Settings(init_timeout=180, console="off"))
            wb.define_metric("epoch")
            wb.define_metric("*", step_metric="epoch")
        except Exception as e:
            print(f"[wandb] off for this run: {type(e).__name__}: {e}", flush=True)
    xmap, ymap = xte[:N_MAPS], yte[:N_MAPS].cpu().numpy()
    n_tr, stop, t_start = len(ytr), None, time.time()

    def checkpoint(epoch):
        ckpt.parent.mkdir(exist_ok=True)
        tmp = ckpt.with_suffix(f".tmp{os.getpid()}")
        torch.save(dict(model=model.state_dict(), gen=gen.get_state(), curve=rec["curve"], maps=maps, epoch=epoch,
                        elapsed=elapsed + time.time() - t_start, resumed_at=rec.get("resumed_at", [])), tmp)
        tmp.replace(ckpt)

    for epoch in range(first, EARLY["max_epochs"] + 1):
        model.train()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.time()
        perm = torch.randperm(n_tr, generator=gen).to(dev)
        correct = torch.zeros((), device=dev)
        for i in range(0, n_tr, BATCH):
            idx = perm[i:i + BATCH]
            xb = D.therm_flat(D.augment(raw[idx])) if raw is not None else xtr[idx]
            votes = model.update(xb, ytr[idx])
            if job["model"] == "ising":
                I.coupling_step(model, COUPLING[0], COUPLING[1], GEOM)
            correct += (votes.argmax(1) == ytr[idx]).sum()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_s = time.time() - t0
        model.eval()
        val, fired, ever = FM.evaluate(model, xva, yva)
        test, _, _ = FM.evaluate(model, xte, yte)
        mask = model.ta_state >= model.n_states
        length = mask.sum(dim=1)
        row = dict(epoch=epoch, train_acc_running=100 * float(correct) / n_tr, val_acc=val, test_acc=test, train_s=train_s,
                   clauses_total=int(mask.shape[0]), clauses_in_use=int((length > 0).sum()), frac_clauses_firing=ever,
                   firing_clauses_per_example=fired, literals_total=int(length.sum()), max_clause_len=int(length.max()),
                   **I.clause_stats(mask, GEOM, K))
        del mask
        rec["curve"].append(row)
        best = max(rec["curve"], key=lambda r: r["val_acc"])         # the first epoch with the best validation accuracy
        row["best_val_acc"], row["epochs_since_improvement"] = best["val_acc"], epoch - best["epoch"]
        log = dict(row)
        if epoch == 1 or epoch % MAP_EVERY == 0:
            m, p = activation_maps(model, xmap)
            maps[epoch] = (m, p)
            if wb is not None:
                try:
                    import matplotlib.pyplot as plt
                    import wandb
                    fig = map_figure(raw_test, m, p, ymap, f"{job['tag']}, epoch {epoch}")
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
        print(f"[{job['tag']}] epoch {epoch:4d} train {row['train_acc_running']:6.2f} val {val:6.2f} (best {best['val_acc']:.2f} at {best['epoch']}) "
              f"test {test:6.2f} | len {row['mean_clause_len']:.1f} in use {row['clauses_in_use']} firing/example {fired:.1f} | {train_s:.1f}s", flush=True)
        hours = (elapsed + time.time() - t_start) / 3600
        if epoch >= EARLY["min_epochs"] and epoch - best["epoch"] >= EARLY["patience"]:
            stop = "patience"
        elif hours >= EARLY["time_cap_h"]:
            stop = "time cap"
        elif epoch == EARLY["max_epochs"]:
            stop = "max epochs"
        if stop:
            break
        if epoch % CKPT_EVERY == 0 or R.STOP.exists():
            checkpoint(epoch)
        if R.STOP.exists():
            raise KeyboardInterrupt
    best = max(rec["curve"], key=lambda r: r["val_acc"])
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    ep = sorted(maps)
    np.savez_compressed(OUT / "maps" / f"{job['tag']}.npz", images=raw_test, labels=ymap, epochs=np.array(ep),
                        maps=np.stack([maps[e][0] for e in ep]), preds=np.stack([maps[e][1] for e in ep]))
    rec.update(status="done", finished=time.strftime("%Y-%m-%dT%H:%M:%S"), stop=stop, epochs_run=rec["curve"][-1]["epoch"],
               hours=(elapsed + time.time() - t_start) / 3600, train_s_per_epoch_mean=float(np.mean([r["train_s"] for r in rec["curve"]])),
               at_best={k: v for k, v in best.items() if k != "train_s"})
    R.write(rec, out)
    ckpt.unlink(missing_ok=True)
    if wb is not None:
        try:
            wb.summary.update({f"best/{k}": v for k, v in rec["at_best"].items()})
            wb.summary.update(dict(stop=rec["stop"], epochs_run=rec["epochs_run"], hours=rec["hours"]))
            wb.finish()
        except Exception as e:
            print(f"[wandb] finish failed: {e}", flush=True)


# ---------------------------------------------------------------------------- report
def rec_of(tag):
    try:
        r = json.loads((OUT / "runs" / f"{tag}.json").read_text())
        return r if r.get("status") == "done" else None
    except FileNotFoundError:
        return None


def maps_over_epochs(clauses, aug, example, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = {}
    for m in MODELS:
        f = OUT / "maps" / f"{'REF_' if m != 'ising' else ''}{m}_cifar10_c{clauses}{'_aug' if aug else ''}_s0.npz"
        if f.exists():
            data[m] = np.load(f)
    if not data:
        return False
    epochs = sorted({int(e) for z in data.values() for e in z["epochs"]})
    if len(epochs) > 9:                                              # at most 9 columns, evenly spread, the last one kept
        epochs = sorted({epochs[round(k * (len(epochs) - 1) / 8)] for k in range(9)})
    fig, axes = plt.subplots(len(data), len(epochs) + 1, figsize=(1.4 * (len(epochs) + 1), 1.65 * len(data) + 0.9), squeeze=False)
    for r, (m, z) in enumerate(data.items()):
        axes[r][0].imshow(z["images"][example], interpolation="nearest")
        axes[r][0].set_ylabel(m, fontsize=8)
        axes[r][0].set_title(CLASSES[int(z["labels"][example])], fontsize=8)
        have = {int(e): k for k, e in enumerate(z["epochs"])}
        for c, e in enumerate(epochs, 1):
            ax = axes[r][c]
            if e in have:
                mp = z["maps"][have[e]][example]
                v = max(1.0, float(np.abs(mp).max()))
                ax.imshow(mp, cmap=_cmap(), vmin=-v, vmax=v, interpolation="nearest")
                ax.set_title(f"{e}: {CLASSES[int(z['preds'][have[e]][example])]}", fontsize=7)
            else:
                ax.axis("off")                                      # this run had stopped before that epoch
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"CIFAR-10, {clauses} clauses per class{', augmentation' if aug else ''}: activation map of the prediction over training\n"
                 "red: firing clauses of the predicted class need bits of the pixel on; blue: off; gray: not used (scaled per panel). "
                 "Title: epoch and prediction", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def report():
    js = jobs()
    g = defaultdict(dict)
    for j in js:
        r = rec_of(j["tag"])
        if r is not None:
            g[(j["clauses"], j["aug"])][j["model"]] = r
    n_done = sum(len(v) for v in g.values())
    e = EARLY
    L = ["# Complete CIFAR-10 example: Ising-coupled machine against TsetlinMachine and FuzzyTsetlinMachine", "",
         f"Generated by `python code/full_cifar.py report` from `results/full_cifar/runs/*.json` ({n_done} of {len(js)} runs). W&B: project "
         "`TM_ISING`, group `cifar_full`; reference runs are named `REF_...` and tagged `REF`.", "",
         f"Flat CIFAR-10, 3-level colour thermometer, 45 000 / 5 000 / 10 000, batch {BATCH}, seed 0, one run per row. Early stopping: any "
         f"improvement of the validation accuracy restarts the patience of {e['patience']} epochs (at least {e['min_epochs']}, at most "
         f"{e['max_epochs']} epochs). Augmentation: random crop after padding 4 and horizontal flip. All numbers at the epoch with the best "
         f"validation accuracy. T = 25 per 1 000 clauses per class, s 10, literal budget {BUDGET}; the fuzzy machine with tolerance {FUZZY_LF}, "
         f"at the same s and at s {FUZZY_OWN_S:g}. "
         f"The fuzzy machine at s 10 is not run above {FUZZY_SAME_S_MAX} clauses per class (memory, `LIBRARY_GAPS.md`).", ""]
    for (n, aug), rows in sorted(g.items(), key=lambda t: (t[0][0], not t[0][1])):
        L += [f"## {n} clauses per class, {'with' if aug else 'without'} augmentation", "",
              "| Model | Test accuracy | Validation | Train | Best epoch | Epochs run | Stopped by | Literals per clause | Clauses in use (of "
              f"{n * 10}) | Clauses that fire on validation | Firing clauses per example | Included literals in total | Overlap | Train s/epoch | Hours |",
              "|" + "---|" * 15]
        for m in MODELS:
            if m in rows:
                r, b = rows[m], rows[m]["at_best"]
                L.append(f"| {NAME[m]} | {b['test_acc']:.2f} | {b['val_acc']:.2f} | {b['train_acc_running']:.2f} | {b['epoch']} | {r['epochs_run']} | "
                         f"{r['stop']} | {b['mean_clause_len']:.1f} | {b['clauses_in_use']} | {100 * b['frac_clauses_firing']:.1f} % | "
                         f"{b['firing_clauses_per_example']:.1f} | {b['literals_total']} | {b['mean_jaccard']:.3f} | {r['train_s_per_epoch_mean']:.1f} | {r['hours']:.1f} |")
        L.append("")
    figs = []
    for n, augs in SIZES:
        for aug in augs:
            for ex in range(3):
                p = J.PROG / "figures" / "full_cifar" / f"maps_c{n}{'_aug' if aug else ''}_example{ex}.png"
                if maps_over_epochs(n, aug, ex, p):
                    figs.append(p.name)
    if figs:
        L += ["## Activation maps over training", "",
              f"For a test image, per model (rows) and every {MAP_EVERY}th epoch (columns): the pixels that the firing clauses of the predicted "
              "class rest on. Files in `figures/full_cifar/`: " + ", ".join(f"`{f}`" for f in figs) + f". The maps of {N_MAPS} test images are "
              "logged to W&B as `activation_maps`.", ""]
    (J.PROG / "REPORT_cifar_full.md").write_text("\n".join(L) + "\n")
    print(f"REPORT_cifar_full.md written ({n_done} of {len(js)} runs), {len(figs)} figures; "
          + ", ".join(f"{k[0]}{'a' if k[1] else ''}: {len(v)}" for k, v in sorted(g.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "list", "report"])
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    todo = [j for j in jobs() if a.only in j["tag"]]
    if a.cmd == "list":
        print("\n".join(j["tag"] for j in todo))
        return
    if a.cmd == "report":
        return report()
    dev = torch.device(a.device)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    done = failed = 0
    for job in todo:
        if R.STOP.exists():
            print("STOP file present: exiting", flush=True)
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
            print(f"[{job['tag']}] stopped; it continues from its last checkpoint next time", flush=True)
            break
        except Exception as e:
            failed += 1
            print(f"[{job['tag']}] FAILED: {type(e).__name__}: {e}", flush=True)
        finally:
            lock.unlink(missing_ok=True)
    print(f"cifar_full: {done} done, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
