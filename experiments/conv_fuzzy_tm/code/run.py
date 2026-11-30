"""Run the jobs of one phase: ``python code/run.py e1 [--only <part of a tag>] [--device cuda:0]``.

One record per run in results/runs/<tag>.json (results/smoke/ for the smoke phase). Runs are
claimed with lock files, so several runners can share a phase. Per epoch: one shuffled pass of
update() calls, then validation (where the job has a validation set) and test accuracy.
MNIST / Fashion-MNIST run a fixed number of epochs; CIFAR-10 stops early on validation accuracy
(the reference programme's rule) and reports the test accuracy at the best-validation epoch.
A checkpoint is written every 10 epochs and a restarted run continues from it (the random streams
restart, so it is not a bit-for-bit continuation). A file STOP in the programme folder makes every
runner exit after its current epoch.

W&B (CFC_WANDB=0 turns it off): CIFAR-10 runs go to ``simulamet_mlc/TM_CIFAR`` (group ``cfc``),
the others to ``simulamet_mlc/TM_CONV_FUZZY`` (group = phase).
"""
import argparse
import json
import math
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
from convfuzzy import ConvFuzzyTM  # noqa: E402

import torchtsetlin as tt  # noqa: E402

PROG = J.PROG
STOP = PROG / "STOP"


class Stopped(Exception):
    pass


def build(job, shape):
    """The model of a job. max_chunk_elements is raised so that a batch is evaluated in one chunk
    (the dense (B, P, C) outputs of the fuzzy prototype; the same value for the reference)."""
    Z, H, W = shape
    P = ((H - job["patch"]) + 1) * ((W - job["patch"]) + 1)
    chunk = max(2 ** 27, 2 ** math.ceil(math.log2(1.1 * job["batch"] * P * (10 * job["clauses"] + 2 * (Z * job["patch"] ** 2 + 64)))))
    # Very large models: bound the dense (chunk, P, C) outputs (2**33 float16 values are 16 GiB);
    # a batch is then evaluated in two or more chunks and still committed once.
    chunk = min(chunk, 2 ** int(os.environ.get("CFC_MAX_CHUNK_LOG2", "33")))
    kw = dict(patch_size=job["patch"], position_encoding=job["position"], input_shape=shape, max_chunk_elements=chunk)
    if job["model"] == "fuzzy":
        return ConvFuzzyTM(10, job["clauses"], job["T"], job["s"], max_failed_literals=job["LF"],
                           max_included_literals=job["L"], patch_rule=job["rule"], clause_weights=job["weights"],
                           drop_clause_p=job.get("drop", 0.0), negative_classes=job.get("negatives", "all"), **kw)
    return tt.ConvTsetlinMachine(10, job["clauses"], job["T"], job["s"], weighted=True, max_included_literals=job["L"], **kw)


def predict(model, x, batch):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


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
    if job["phase"] in ("smoke", "price") or os.environ.get("CFC_WANDB", "1") == "0":
        return None
    try:
        import wandb
        os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
        cifar = job["dataset"] == "cifar10"
        (PROG / ".cache").mkdir(exist_ok=True)
        run = wandb.init(entity=os.environ.get("CFC_WANDB_ENTITY", "simulamet_mlc"),
                         project="TM_CIFAR" if cifar else os.environ.get("CFC_WANDB_PROJECT", "TM_CONV_FUZZY"),
                         id=f"cfc-{job['tag']}", name=job["tag"], group="cfc" if cifar else job["phase"],
                         job_type=job["phase"], tags=[job["model"], job["dataset"], f"c{job['clauses']}"], config=config,
                         resume="allow", dir=str(PROG / ".cache"), settings=wandb.Settings(init_timeout=180, console="off"))
        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")
        return run
    except Exception as e:                                      # tracking must never break training
        print(f"[wandb] off for this run: {type(e).__name__}: {e}", flush=True)
        return None


def train(job, dev, out):
    smoke = job["phase"] == "smoke"
    d = D.load(job["dataset"], val=job["val"])
    sub = job.get("subset") or (None, None, None)
    t = lambda k, n: torch.as_tensor(d[k][:n] if n else d[k]).to(dev)  # noqa: E731
    xtr, ytr, xte, yte = t("x_train", sub[0]), t("y_train", sub[0]), t("x_test", sub[2]), t("y_test", sub[2])
    xva, yva = (t("x_val", sub[1]), t("y_val", sub[1])) if job["val"] else (None, None)
    n_tr, bs = len(ytr), job["batch"]
    raw = None
    if job.get("aug"):                               # raw training images: augmented and encoded per batch
        assert job["dataset"] == "cifar10", "augmentation is defined for CIFAR-10 here"
        raw = torch.as_tensor(D.cifar_raw_train()[:n_tr]).to(dev)
        assert torch.equal(D.therm_encode(raw[:64]), xtr[:64]), "the device-side encoding differs from the reference's"
    torch.manual_seed(job["seed"])
    gen = torch.Generator().manual_seed(job["seed"])
    model = build(job, tuple(xtr.shape[1:])).to(dev)
    early = job.get("early", J.EARLY) if job["dataset"] == "cifar10" else None
    hp = dict({k: v for k, v in job.items() if k not in ("tag", "phase")}, model_class=type(model).__name__,
              clauses_per_class=job["clauses"], clauses_total=model.n_clauses_total, n_literals=model.n_literals,
              batch_size=bs, early_stopping=early, n_train=n_tr, patches=model._patches_per_example(xtr[:1]))
    rec = dict(tag=job["tag"], phase=job["phase"], hp=hp, env=environment(dev), argv=sys.argv, status="running", curve=[],
               elapsed_s=0.0, best=dict(val=-1.0, epoch=0, since=0), started=time.strftime("%Y-%m-%dT%H:%M:%S"))

    if job.get("price_updates"):                                 # pricing: timed updates and one evaluation
        n = job["price_updates"]
        model.train()
        for i in range(8):
            model.update(xtr[i * bs:(i + 1) * bs], ytr[i * bs:(i + 1) * bs])
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        t0 = time.time()
        for i in range(8, 8 + n):
            model.update(xtr[i * bs:(i + 1) * bs], ytr[i * bs:(i + 1) * bs])
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        upd = (time.time() - t0) / n
        t0 = time.time()
        predict(model, xte[:2000], 250)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        ev = (time.time() - t0) / 2000
        rec.update(status="done", s_per_update=upd, train_s_per_epoch=upd * math.ceil(n_tr / bs),
                   eval_s_per_epoch=ev * (len(yte) + (len(yva) if yva is not None else 0)),
                   peak_gpu_gib=torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else 0.0)
        write(rec, out)
        print(f"[{job['tag']}] {upd * 1000:.0f} ms per update, {rec['train_s_per_epoch']:.0f} s per epoch + "
              f"{rec['eval_s_per_epoch']:.0f} s evaluation, peak {rec['peak_gpu_gib']:.1f} GiB", flush=True)
        return

    ckpt, epoch = PROG / ".cache" / "ckpt" / f"{job['tag']}.pt", 0
    if ckpt.exists() and not smoke:
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"])
        rec, epoch = c["rec"], c["epoch"]
        rec.setdefault("resumed_at", []).append(epoch)
        print(f"[{job['tag']}] resumed after epoch {epoch}", flush=True)
    best = rec["best"]
    wb = tracker(job, dict(hp, env=rec["env"]))
    eval_batch = max(8, min(500, 2 ** 31 // max(1, hp["patches"] * model.n_clauses_total)))
    max_epochs = early["max_epochs"] if early else job["epochs"]
    stop = None
    while stop is None:
        epoch += 1
        model.train()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        t0 = time.time()
        perm = torch.randperm(n_tr, generator=gen).to(dev)
        correct = torch.zeros((), dtype=torch.long, device=dev)
        for i in range(0, n_tr, bs):
            idx = perm[i:i + bs]
            xb = xtr[idx] if raw is None else D.therm_encode(D.augment(raw[idx]))
            correct += (model.update(xb, ytr[idx]).argmax(1) == ytr[idx]).sum()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_s = time.time() - t0
        t0 = time.time()
        test_acc = 100 * float((predict(model, xte, eval_batch).argmax(1) == yte).float().mean())
        val_acc = 100 * float((predict(model, xva, eval_batch).argmax(1) == yva).float().mean()) if xva is not None else None
        eval_s = time.time() - t0
        inc = model.include_count.float()
        if val_acc is not None:
            if val_acc > best["val"]:
                best.update(val=val_acc, epoch=epoch, since=0)
            else:
                best["since"] += 1
        rec["elapsed_s"] += train_s + eval_s
        row = dict(epoch=epoch, test_acc=test_acc, val_acc=val_acc, best_val_acc=best["val"] if val_acc is not None else None,
                   epochs_since_improvement=best["since"], train_acc_running=100 * int(correct) / n_tr, train_s=train_s,
                   eval_s=eval_s, examples_per_s=n_tr / train_s, mean_clause_len=float(inc.mean()),
                   frac_empty_clauses=float((inc == 0).float().mean()),
                   peak_gpu_mib=torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else 0.0,
                   mean_weight=float(model.weights.float().mean()), elapsed_s=rec["elapsed_s"])
        rec["curve"].append(row)
        if wb is not None:
            try:
                wb.log({k: v for k, v in row.items() if v is not None})
            except Exception as e:
                print(f"[wandb] log failed: {e}", flush=True)
                wb = None
        print(f"[{job['tag']}] epoch {epoch:3d} test {test_acc:6.2f}" + (f" val {val_acc:6.2f} best {best['val']:6.2f}@{best['epoch']}" if val_acc is not None else "")
              + f" train {row['train_acc_running']:6.2f} | {train_s:.1f}s + {eval_s:.1f}s | len {row['mean_clause_len']:.1f}", flush=True)
        if early and epoch >= early["min_epochs"] and best["since"] >= early["patience"]:
            stop = "patience"
        elif epoch >= max_epochs:
            stop = "max_epochs"
        elif early and rec["elapsed_s"] >= early["time_cap_h"] * 3600:
            stop = "time_cap"
        if stop:
            c = rec["curve"]
            rec.update(status="done", stop_reason=stop, epochs_run=len(c), test_acc_last=c[-1]["test_acc"],
                       train_s_per_epoch_mean=float(np.mean([r["train_s"] for r in c])),
                       peak_gpu_mib=max(r["peak_gpu_mib"] for r in c), mean_clause_len=c[-1]["mean_clause_len"],
                       finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
            if job["val"]:
                b = c[best["epoch"] - 1]
                rec.update(best_epoch=best["epoch"], best_val_acc=b["val_acc"], test_acc_at_best=b["test_acc"],
                           val_acc_last=c[-1]["val_acc"])
        write(rec, out)
        if not smoke and not stop and (epoch % job.get("ckpt_every", 10) == 0 or STOP.exists()):
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "rec": rec, "epoch": epoch}, tmp)
            tmp.replace(ckpt)
        if STOP.exists() and not stop:
            if wb is not None:
                wb.finish(exit_code=143)
            raise Stopped
    ckpt.unlink(missing_ok=True)
    if wb is not None:
        try:
            wb.summary.update({k: v for k, v in rec.items() if k not in ("curve", "hp", "env", "argv", "best") and v is not None})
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
    if a.phase in ("e2", "c1"):
        print(f"{a.phase} uses the fuzzy setting {J.choice()}", flush=True)
    if a.phase == "c2":
        if J.choice_cifar() is None:
            sys.exit("c2 needs results/choice_cifar.json: run  python code/report.py --choose-cifar  after c1")
        print(f"c2 uses the c1 arm {J.choice_cifar()}", flush=True)
    done = failed = 0
    for k, job in enumerate(todo, 1):
        if STOP.exists():
            print("STOP file present: exiting", flush=True)
            break
        out, lock = out_dir / f"{job['tag']}.json", out_dir / f"{job['tag']}.lock"
        try:
            if a.phase != "smoke" and json.loads(out.read_text()).get("status") in ("done", "oom"):
                continue
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if not claim(lock):
            continue
        print(f"[{k}/{len(todo)}] {job['tag']}", flush=True)
        try:
            train(job, dev, out)
            done += 1
        except Stopped:
            print(f"[{job['tag']}] stopped (STOP file); it continues from its checkpoint next time", flush=True)
            break
        except torch.OutOfMemoryError as e:
            failed += 1
            write(dict(tag=job["tag"], phase=job["phase"], status="oom", error=str(e)[:500]), out)
            print(f"[{job['tag']}] OUT OF MEMORY on {a.device}: {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache()
        except Exception as e:
            failed += 1
            print(f"[{job['tag']}] FAILED: {type(e).__name__}: {e}", flush=True)
        finally:
            lock.unlink(missing_ok=True)
    print(f"{a.phase}: {done} done, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
