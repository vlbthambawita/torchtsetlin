"""Run the jobs of one phase: ``python code/run.py d1 [--only <part of a tag>] [--device cuda:0]``.

One record per run in results/runs/<tag>.json (results/smoke/ for the smoke phase), mirrored to
W&B ``simulamet_mlc/TM_DIFF`` (group = phase, id ``dtm-<tag>``; DTM_WANDB=0 turns it off). Runs
are claimed with lock files, so several runners can share a phase.

Per epoch: one shuffled pass with ``loss.backward()`` and an Adam step, then, on the evaluation
split (validation where the job has one, else test): the accuracy of the soft model and the
accuracy of the **thresholded** model, exported with ``to_tsetlin()`` and evaluated by the
library. The reported number is the thresholded accuracy at the last epoch.
"""
import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import jobs as J  # noqa: E402
from convdifftm import ConvDiffTM  # noqa: E402
from difftm import DiffTM  # noqa: E402

import torchtsetlin as tt  # noqa: E402

PROG = J.PROG
STOP = PROG / "STOP"


def environment(dev):
    try:
        sha = subprocess.check_output(["git", "-C", str(PROG), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        sha = "unknown"
    return dict(host=platform.node(), python=sys.version.split()[0], torch=torch.__version__, torchtsetlin=tt.__version__,
                gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", git_sha=sha)


def write(rec, path):
    tmp = Path(path).with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec, indent=1, default=float) + "\n")
    tmp.replace(path)


def tracker(job, config):
    if os.environ.get("DTM_WANDB", "1") == "0" or (job["phase"] == "smoke" and os.environ.get("DTM_WANDB_SMOKE", "0") != "1"):
        return None
    try:
        import wandb
        os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
        (PROG / ".cache").mkdir(exist_ok=True)
        run = wandb.init(entity=os.environ.get("DTM_WANDB_ENTITY", "simulamet_mlc"),
                         project=os.environ.get("DTM_WANDB_PROJECT", "TM_DIFF"), id=f"dtm-{job['tag']}", name=job["tag"],
                         group=job["phase"], job_type=job["phase"], tags=[job["clause"], job["dataset"], f"c{job['clauses']}", job.get("model", "diff")],
                         config=config, resume="allow", dir=str(PROG / ".cache"),
                         settings=wandb.Settings(init_timeout=180, console="off"))
        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")
        return run
    except Exception as e:                                      # tracking must never break training
        print(f"[wandb] off for this run: {type(e).__name__}: {e}", flush=True)
        return None


@torch.no_grad()
def evaluate(model, x, y, batch=2000):
    """Soft and thresholded accuracy (%), and statistics of the thresholded clauses."""
    lib = model.to_tsetlin()
    batch = getattr(model, "eval_batch", batch)                 # conv: (B, P, C) bounded
    img = getattr(model, "image", lambda t: t)                  # conv: the library model takes (B, Z, H, W)
    noisy = getattr(model, "gate_noise0", 0.0) > 0 and getattr(model, "stochastic_eval", True)
    was_training = model.training
    model.eval()                                                # no gate noise: "soft" is the frozen training model
    soft = hard = sampled = 0
    fire = dict(fire1=0, fire8=0, expected=0)
    fired = torch.zeros(model.w.shape[0], dtype=torch.bool, device=x.device)
    for i in range(0, len(x), batch):
        xb, yb = x[i:i + batch], y[i:i + batch]
        soft += int((model(xb).argmax(1) == yb).sum())
        hard += int((lib.predict(img(xb)) == yb).sum())
        fired |= (lib.evaluate_clauses(img(xb)) > 0).any(dim=0)
        if noisy:                                               # one sample of the gates per batch, at the starting noise
            g, model.gate_noise = model.gate_noise, model.gate_noise0
            model.train()
            sampled += int((model(xb).argmax(1) == yb).sum())
            model.eval()
            model.gate_noise = g
            q = model.fire_probability(xb, model.gate_noise0)   # the stochastic machine: fresh gates at every firing
            for k, n in (("fire1", 1), ("fire8", 8)):
                v = sum(model.votes_from(torch.bernoulli(q)) for _ in range(n))
                fire[k] += int((v.argmax(1) == yb).sum())
            fire["expected"] += int((model.votes_from(q).argmax(1) == yb).sum())
    model.train(was_training)
    extra = {}
    if noisy:
        p = model.include_probability(model.gate_noise0)
        extra = dict(sampled_acc=100 * sampled / len(x), frac_undecided_gates=float(((p > 0.05) & (p < 0.95)).float().mean()),
                     sampled_clause_len=float(p.sum(dim=1).mean()), **{f"{k}_acc": 100 * v / len(x) for k, v in fire.items()})
    length = model.clause_length().float()
    empty = length == 0
    return dict(soft_acc=100 * soft / len(x), hard_acc=100 * hard / len(x), gap=100 * (soft - hard) / len(x),
                mean_clause_len=float(length.mean()), max_clause_len=float(length.max()),
                frac_empty_clauses=float(empty.float().mean()),
                frac_dead_clauses=float((~fired & ~empty).float().mean()), **extra)      # dead: not empty, yet never match


def train_reference(job, dev, out):
    """An automata reference (TsetlinMachine, FuzzyTsetlinMachine or ConvTsetlinMachine) on the same
    arrays: batched update() calls, accuracy after every epoch, the last epoch reported. With
    ``val`` the per-epoch number is the validation accuracy and the test accuracy is recorded next
    to it; the record also holds the test accuracy at the best validation epoch."""
    d = D.load(job["dataset"], val=job.get("val", False))
    n = job.get("subset")
    t = lambda k: torch.as_tensor(d[k][:n] if n else d[k]).to(dev)  # noqa: E731
    xtr, ytr, xte, yte = t("x_train"), t("y_train"), t("x_test"), t("y_test")
    val = bool(job.get("val"))
    xev, yev = (t("x_val"), t("y_val")) if val else (xte, yte)
    K = int(max(d["y_train"].max(), d["y_test"].max())) + 1
    torch.manual_seed(job["seed"])
    img = lambda x: x  # noqa: E731
    if job["model"] == "tm":
        model = tt.TsetlinMachine(xtr.shape[1], K, job["clauses"], T=job["T"], s=job["s"]).to(dev)
    elif job["model"] == "ctm":
        shape = tuple(job["input_shape"])
        img = lambda x: x.reshape(x.shape[0], *shape)  # noqa: E731
        model = tt.ConvTsetlinMachine(K, job["clauses"], T=job["T"], s=job["s"], patch_size=job["patch_size"],
                                      position_encoding=job["position_encoding"], input_shape=shape,
                                      weighted=job["weighted"]).to(dev)
    else:
        model = tt.FuzzyTsetlinMachine(xtr.shape[1], K, job["clauses"], T=job["T"], s=job["s"],
                                       max_failed_literals=job["LF"], max_included_literals=job["L"]).to(dev)
    gen = torch.Generator().manual_seed(job["seed"])
    hp = dict({k: v for k, v in job.items() if k not in ("tag", "phase")}, n_features=int(model.n_features), n_classes=K,
              clauses_total=model.n_clauses_total, n_train=len(ytr), eval_split="val" if val else "test",
              exported_class=type(model).__name__)
    rec = dict(tag=job["tag"], phase=job["phase"], hp=hp, env=environment(dev), argv=sys.argv, status="running", curve=[],
               started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    wb = tracker(job, dict(hp, env=rec["env"]))

    def accuracy(x, y):
        with torch.no_grad():
            return 100 * sum(int((model.predict(img(x[i:i + 2000])) == y[i:i + 2000]).sum()) for i in range(0, len(y), 2000)) / len(y)

    for epoch in range(1, job["epochs"] + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(ytr), generator=gen).to(dev)
        for i in range(0, len(ytr), job["batch"]):
            idx = perm[i:i + job["batch"]]
            model.update(img(xtr[idx]), ytr[idx])
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_s = time.time() - t0
        model.eval()
        acc = accuracy(xev, yev)
        length = model.include_count.float()
        row = dict(epoch=epoch, hard_acc=acc, soft_acc=acc, gap=0.0, mean_clause_len=float(length.mean()),
                   max_clause_len=float(length.max()), frac_empty_clauses=float((length == 0).float().mean()), train_s=train_s)
        if val:
            row.update(test_hard_acc=accuracy(xte, yte))
            row["test_soft_acc"] = row["test_hard_acc"]
        rec["curve"].append(row)
        if wb is not None:
            try:
                wb.log(row)
            except Exception as e:
                print(f"[wandb] log failed: {e}", flush=True)
                wb = None
        if epoch % 10 == 0 or epoch == job["epochs"]:
            print(f"[{job['tag']}] epoch {epoch:3d} {'val' if val else 'test'} {acc:6.2f} | len {row['mean_clause_len']:.1f} | {train_s:.1f}s", flush=True)
        if STOP.exists():
            raise KeyboardInterrupt
    last = rec["curve"][-1]
    rec.update(status="done", finished=time.strftime("%Y-%m-%dT%H:%M:%S"), hard_acc=last["hard_acc"], soft_acc=last["soft_acc"],
               gap=0.0, mean_clause_len=last["mean_clause_len"], frac_empty_clauses=last["frac_empty_clauses"],
               train_s_per_epoch_mean=float(np.mean([r["train_s"] for r in rec["curve"]])))
    if val:
        best = max(rec["curve"], key=lambda r: r["hard_acc"])     # the first epoch with the best validation accuracy
        rec.update(test_soft_acc=last["test_soft_acc"], test_hard_acc=last["test_hard_acc"], best_epoch=best["epoch"],
                   best_val_hard_acc=best["hard_acc"], test_hard_acc_at_best=best["test_hard_acc"],
                   mean_clause_len_at_best=best["mean_clause_len"])
    write(rec, out)
    if wb is not None:
        try:
            wb.summary.update({k: v for k, v in rec.items() if k not in ("curve", "hp", "env", "argv")})
            wb.finish()
        except Exception as e:
            print(f"[wandb] finish failed: {e}", flush=True)


def train(job, dev, out):
    if job.get("model", "diff") != "diff":
        return train_reference(job, dev, out)
    d = D.load(job["dataset"], val=job["val"])
    n = job.get("subset")
    t = lambda k: torch.as_tensor(d[k][:n] if n else d[k]).to(dev)  # noqa: E731
    xtr, ytr = t("x_train"), t("y_train")
    split = "val" if job["val"] else "test"
    xev, yev = t(f"x_{split}"), t(f"y_{split}")
    xte, yte = t("x_test"), t("y_test")
    K = int(max(d["y_train"].max(), d["y_test"].max())) + 1
    torch.manual_seed(job["seed"])
    common = dict(clause=job["clause"], max_failed_literals=job["LF"], temperature=job["t"], ste_backward=job["ste_backward"],
                  and_backward=job["and_backward"], clause_weights=job["clause_weights"], gate_noise=job.get("gate_noise", 0.0),
                  seed=job["seed"])
    if job.get("conv"):                                          # phases cv / cv2: the convolutional straight-through model
        torch.backends.cuda.matmul.allow_tf32 = True            # 0 / 1 operands and integer sums below 2^24: exact in TF32
        model = ConvDiffTM(tuple(job["input_shape"]), K, job["clauses"], patch_size=job["patch_size"],
                           position_encoding=job["position_encoding"], or_backward=job["or_backward"],
                           or_tau=job["or_tau"], **common).to(dev)
    else:
        model = DiffTM(xtr.shape[1], K, job["clauses"], **common).to(dev)
    model.gate_noise0 = model.gate_noise                        # the starting noise (the statistics use it when it is annealed)
    opt = torch.optim.Adam(model.parameters(), lr=job["lr"])
    gen = torch.Generator().manual_seed(job["seed"])
    hp = dict({k: v for k, v in job.items() if k not in ("tag", "phase")}, n_features=int(xtr.shape[1]), n_classes=K,
              clauses_total=int(model.w.shape[0]), parameters=sum(p.numel() for p in model.parameters()),
              n_train=len(ytr), eval_split=split, exported_class=type(model.to_tsetlin()).__name__)
    rec = dict(tag=job["tag"], phase=job["phase"], hp=hp, env=environment(dev), argv=sys.argv, status="running", curve=[],
               started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    wb = tracker(job, dict(hp, env=rec["env"]))
    bs, n_tr = job["batch"], len(ytr)
    raw = None
    if job.get("aug"):                                           # raw training images: augmented and encoded per batch
        raw = torch.as_tensor(D.cifar_raw_train()[:n] if n else D.cifar_raw_train()).to(dev)
        assert torch.equal(D.therm_flat(raw[:512]), xtr[:512]), "the thermometer on the device does not give the stored bits"
    early, select = job.get("early"), job.get("select", "hard_acc")
    ckpt_every = int(os.environ.get("DTM_CKPT", "25")) if early else 0
    ckpt = PROG / "models" / f"{job['tag']}.pt"
    first, elapsed, stop = 1, 0.0, None
    if ckpt_every and ckpt.exists():                             # an interrupted long run continues from its last checkpoint
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"].cpu())
        torch.set_rng_state(ck["rng"].cpu())
        if dev.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), dev)
        rec["curve"], first, elapsed = ck["curve"], ck["epoch"] + 1, ck["elapsed"]
        rec["resumed_at"] = rec.get("resumed_at", []) + [ck["epoch"]]
        del ck
        print(f"[{job['tag']}] continuing after epoch {first - 1}", flush=True)

    def save_checkpoint(epoch):
        ckpt.parent.mkdir(exist_ok=True)
        tmp = ckpt.with_suffix(f".tmp{os.getpid()}")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                        curve=rec["curve"], epoch=epoch, elapsed=elapsed), tmp)
        tmp.replace(ckpt)

    t_start = time.time()
    for epoch in range(first, job["epochs"] + 1):
        model.train()
        if job.get("anneal"):                                    # linearly to 0: the last epoch trains the frozen model
            model.gate_noise = model.gate_noise0 * (1 - (epoch - 1) / max(1, job["epochs"] - 1))
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.time()
        perm = torch.randperm(n_tr, generator=gen).to(dev)
        loss_sum = torch.zeros((), device=dev)
        correct = torch.zeros((), device=dev)
        for i in range(0, n_tr, bs):
            idx = perm[i:i + bs]
            votes = model(xtr[idx] if raw is None else D.therm_flat(D.augment(raw[idx])))
            loss = model.loss(votes, ytr[idx], job["loss"], job["tau"])
            if job["lam"]:
                loss = loss + job["lam"] * model.expected_length()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(idx)
            correct += (votes.detach().argmax(1) == ytr[idx]).sum()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_s = time.time() - t0
        row = dict(epoch=epoch, loss=float(loss_sum) / n_tr, train_acc_running=100 * float(correct) / n_tr, train_s=train_s,
                   **evaluate(model, xev, yev))
        if split == "val":                                       # the test set every epoch, read only at the best validation epoch
            te = evaluate(model, xte, yte)
            row.update(test_hard_acc=te["hard_acc"], test_soft_acc=te["soft_acc"],
                       **{f"test_{k}": te[k] for k in ("fire1_acc", "fire8_acc", "expected_acc") if k in te})
        if not np.isfinite(row["loss"]):
            raise RuntimeError(f"the loss is not finite at epoch {epoch}")
        rec["curve"].append(row)
        if wb is not None:
            try:
                wb.log(row)
            except Exception as e:
                print(f"[wandb] log failed: {e}", flush=True)
                wb = None
        print(f"[{job['tag']}] epoch {epoch:3d} loss {row['loss']:.4f} soft {row['soft_acc']:6.2f} hard {row['hard_acc']:6.2f} "
              f"gap {row['gap']:+5.2f} | len {row['mean_clause_len']:.1f} empty {row['frac_empty_clauses']:.2f} "
              f"dead {row['frac_dead_clauses']:.2f} | {train_s:.1f}s"
              + (f" | one firing {row['fire1_acc']:.2f} expected {row['expected_acc']:.2f}" if "fire1_acc" in row else ""), flush=True)
        if early:
            top = max(rec["curve"], key=lambda r: r[select])     # the first epoch with the best selection value
            hours = (elapsed + time.time() - t_start) / 3600
            if epoch >= early["min_epochs"] and epoch - top["epoch"] >= early["patience"]:
                stop = "patience"
            elif hours >= early["time_cap_h"]:
                stop = "time cap"
            elif epoch == job["epochs"]:
                stop = "max epochs"
            if stop:
                break
        if ckpt_every and (epoch % ckpt_every == 0 or STOP.exists()):
            elapsed, t_start = elapsed + time.time() - t_start, time.time()
            save_checkpoint(epoch)
        if STOP.exists():
            raise KeyboardInterrupt
    last = rec["curve"][-1]
    if early:
        top = max(rec["curve"], key=lambda r: r[select])
        rec.update(stop=stop, select=select, epochs_run=last["epoch"], hours=(elapsed + time.time() - t_start) / 3600,
                   at_best={k: v for k, v in top.items() if k not in ("loss", "train_s")})
    rec.update(status="done", finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
               train_s_per_epoch_mean=float(np.mean([r["train_s"] for r in rec["curve"]])),
               best_hard_acc_log_only=max(r["hard_acc"] for r in rec["curve"]),
               **{k: last[k] for k in ("soft_acc", "hard_acc", "gap", "mean_clause_len", "max_clause_len",
                                       "frac_empty_clauses", "frac_dead_clauses", "loss", "sampled_acc",
                                       "frac_undecided_gates", "sampled_clause_len", "fire1_acc", "fire8_acc",
                                       "expected_acc") if k in last})
    if split == "val":
        best = max(rec["curve"], key=lambda r: r["hard_acc"])     # the first epoch with the best thresholded validation accuracy
        rec.update(test_soft_acc=last["test_soft_acc"], test_hard_acc=last["test_hard_acc"], best_epoch=best["epoch"],
                   best_val_hard_acc=best["hard_acc"], test_hard_acc_at_best=best["test_hard_acc"],
                   mean_clause_len_at_best=best["mean_clause_len"])
    write(rec, out)
    ckpt.unlink(missing_ok=True)
    if wb is not None:
        try:
            wb.summary.update({k: v for k, v in rec.items() if k not in ("curve", "hp", "env", "argv", "at_best")})
            wb.summary.update({f"best/{k}": v for k, v in rec.get("at_best", {}).items()})
            wb.finish()
        except Exception as e:
            print(f"[wandb] finish failed: {e}", flush=True)


def claim(lock):
    """Create the lock file. A lock left by a dead process of this host is taken over."""
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                host, pid = lock.read_text().split()
                if host != socket.gethostname() or Path(f"/proc/{pid}").exists():
                    return False
                lock.unlink(missing_ok=True)
            except (ValueError, OSError):
                return False
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=list(J.PHASES))
    ap.add_argument("--only", default="", help="part of a run tag")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    out_dir = PROG / "results" / ("smoke" if a.phase == "smoke" else "runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in J.jobs(a.phase) if a.only in j["tag"]]
    if a.phase in ("d1b", "d2", "cv2") and not J.jobs(a.phase):
        if a.phase == "cv2":
            sys.exit("cv2 has no runs: it needs results/choice_cv.json (python code/report.py --choose-cv after cv)")
        sys.exit(f"{a.phase} has no runs: it needs results/choice_d1.json (python code/report.py --choose after d1)"
                 + (", and at least one function that passes the gate" if a.phase == "d2" else ""))
    done = failed = 0
    for k, job in enumerate(todo, 1):
        if STOP.exists():
            print("STOP file present: exiting", flush=True)
            break
        out, lock = out_dir / f"{job['tag']}.json", out_dir / f"{job['tag']}.lock"
        try:
            if a.phase != "smoke" and json.loads(out.read_text()).get("status") == "done":
                continue
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if not claim(lock):
            continue
        print(f"[{k}/{len(todo)}] {job['tag']}", flush=True)
        try:
            train(job, dev, out)
            done += 1
        except KeyboardInterrupt:
            print(f"[{job['tag']}] stopped; it starts again from its first epoch next time", flush=True)
            break
        except Exception as e:
            failed += 1
            print(f"[{job['tag']}] FAILED: {type(e).__name__}: {e}", flush=True)
        finally:
            lock.unlink(missing_ok=True)
    print(f"{a.phase}: {done} done, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
