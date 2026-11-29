"""Train the fuzzy runs on CIFAR-10: ``python code/run.py [--only <part of a tag>] [--smoke]``.

One record per run in results/runs/<tag>.json (results/smoke/ with --smoke), mirrored to W&B
``simulamet_mlc/TM_CIFAR`` (group ``cfz``, run id ``cfz-<tag>``; CFZ_WANDB=0 turns it off). A run
is claimed with a lock file, so several runners can share the list. Protocol of the reference
(cifar10_batch_clauses/code/train.py): one shuffled pass per epoch, then validation and test
accuracy; early stopping on validation accuracy; the reported number is the test accuracy at the
best-validation epoch. A checkpoint is written every 10 epochs and a restarted run continues from
it (same model and record; the random streams restart, so it is not a bit-for-bit continuation).
A file STOP in the programme folder makes every runner exit after its current epoch.
"""
import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cfz  # noqa: E402

import torchtsetlin as tt  # noqa: E402

STOP = cfz.PROG / "STOP"
SCALARS = ("val_acc", "best_val_acc", "epochs_since_improvement", "test_acc", "train_acc_running", "train_s", "val_s",
           "test_s", "examples_per_s", "commits", "peak_gpu_mib", "mean_clause_len", "frac_empty_clauses",
           "vote_saturation", "elapsed_s")


class Stopped(Exception):
    pass


def class_sums(model, x, batch=1000):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def tracker(job, hp, smoke):
    if smoke or os.environ.get("CFZ_WANDB", "1") == "0":
        return None
    try:
        import wandb
        os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
        cfz.CACHE.mkdir(parents=True, exist_ok=True)
        run = wandb.init(entity=os.environ.get("CFZ_WANDB_ENTITY", "simulamet_mlc"),
                         project=os.environ.get("CFZ_WANDB_PROJECT", "TM_CIFAR"), id=f"cfz-{job['tag']}",
                         name=job["tag"], group="cfz", job_type="cfz", tags=["fuzzy", "flat", f"c{job['clauses']}"],
                         config=hp, resume="allow", dir=str(cfz.CACHE),
                         settings=wandb.Settings(init_timeout=180, console="off"))
        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")
        return run
    except Exception as e:                                      # tracking must never break training
        print(f"[wandb] off for this run: {type(e).__name__}: {e}", flush=True)
        return None


def train(job, dev, out, smoke=False):
    ref = cfz.reference()
    early = job.get("early", cfz.EARLY)
    d = ref.load_data(job["enc"])
    sub = job.get("subset")
    cut = (lambda a, n: a[:n]) if sub else (lambda a, n: a)
    n_sub = sub or (None, None, None)
    xtr = torch.as_tensor(cut(d["x_train"], n_sub[0])).reshape(len(cut(d["x_train"], n_sub[0])), -1).to(dev)
    ytr = torch.as_tensor(cut(d["y_train"], n_sub[0])).to(dev)
    xva = torch.as_tensor(cut(d["x_val"], n_sub[1])).reshape(len(cut(d["x_val"], n_sub[1])), -1).to(dev)
    yva = np.asarray(cut(d["y_val"], n_sub[1]))
    xte = torch.as_tensor(cut(d["x_test"], n_sub[2])).reshape(len(cut(d["x_test"], n_sub[2])), -1).to(dev)
    yte = np.asarray(cut(d["y_test"], n_sub[2]))
    n_tr, n_va, bs, T = len(ytr), len(yva), job["batch"], job["T"]

    torch.manual_seed(job["seed"])
    gen = torch.Generator().manual_seed(job["seed"])
    model = tt.FuzzyTsetlinMachine(xtr.shape[1], 10, n_clauses=job["clauses"], T=T, s=job["s"],
                                   max_failed_literals=job["LF"], max_included_literals=job["L"],
                                   negative_classes=job["negatives"]).to(dev)
    hp = dict(model="fuzzy", model_class="FuzzyTsetlinMachine", encoding=job["enc"], clauses_per_class=job["clauses"],
              clauses_total=model.n_clauses_total, T=T, s=job["s"], max_included_literals=job["L"], budget_mode="gate",
              max_failed_literals=job["LF"], negative_classes=job["negatives"], batch_size=bs, feedback_mode="batch",
              n_states=model.n_states, weighted=False, boost_true_positive=True, n_literals=model.n_literals,
              input_shape=[int(xtr.shape[1])], seed=job["seed"], tag=job["tag"], arm="cfz", why=job["why"],
              reference=cfz.REF, early_stopping=early, commits_per_epoch=math.ceil(n_tr / bs),
              dense_commit=bool(model._dense_commit()),
              data=dict(dataset="CIFAR-10", n_train=n_tr, n_val=n_va, n_test=len(yte), subset=sub))
    rec = ref.new_record("run", dev, tag=job["tag"], hp=hp, status="running", curve=[], elapsed_s=0.0,
                         early=dict(best_val_correct=-1, best_epoch=0, since=0))
    ckpt, epoch = cfz.CACHE / "ckpt" / f"{job['tag']}.pt", 0
    if ckpt.exists() and not smoke:
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"])
        rec, epoch = c["rec"], c["epoch"]
        rec.setdefault("resumed_at", []).append(epoch)
        print(f"[{job['tag']}] resumed after epoch {epoch}", flush=True)
    es = rec["early"]
    wb = tracker(job, dict(hp, env=rec["env"], git_sha=rec["git_sha"]), smoke)
    need = max(1, math.ceil(early["min_delta"] / 100 * n_va - 1e-9))
    best_path = cfz.PROG / "models" / f"{job['tag']}.pt"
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
            votes = model.update(xtr[idx], ytr[idx])                # pre-update vote sums
            correct += (votes.argmax(1) == ytr[idx]).sum()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_s = time.time() - t0
        t0 = time.time()
        va_pred = class_sums(model, xva).argmax(1).cpu().numpy()
        val_s = time.time() - t0
        t0 = time.time()
        te_sums = class_sums(model, xte)
        te_pred = te_sums.argmax(1).cpu().numpy()
        test_s = time.time() - t0
        val_correct = int((va_pred == yva).sum())
        val_acc, test_acc = 100 * val_correct / n_va, 100 * float((te_pred == yte).mean())
        inc = model.include_count.float()
        if es["best_val_correct"] < 0 or val_correct >= es["best_val_correct"] + need:
            es.update(best_val_correct=val_correct, best_epoch=epoch, since=0)
            if not smoke:
                best_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_acc": val_acc, "test_acc": test_acc,
                            "hp": hp}, best_path)
        else:
            es["since"] += 1
        rec["elapsed_s"] += train_s + val_s + test_s
        row = {"epoch": epoch, "val_acc": val_acc, "best_val_acc": 100 * es["best_val_correct"] / n_va,
               "epochs_since_improvement": es["since"], "test_acc": test_acc,
               "train_acc_running": 100 * int(correct) / n_tr, "train_s": train_s, "val_s": val_s, "test_s": test_s,
               "examples_per_s": n_tr / train_s, "commits": epoch * math.ceil(n_tr / bs),
               "peak_gpu_mib": torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else 0.0,
               "mean_clause_len": float(inc.mean()), "frac_empty_clauses": float((inc == 0).float().mean()),
               "vote_saturation": float((te_sums.max(1).values >= T).float().mean()), "elapsed_s": rec["elapsed_s"]}
        rec["curve"].append(row)
        if wb is not None:
            try:
                wb.log({"epoch": epoch, **{k: row[k] for k in SCALARS}})
            except Exception as e:
                print(f"[wandb] log failed: {e}", flush=True)
                wb = None
        print(f"[{job['tag']}] epoch {epoch:3d} val {val_acc:6.2f} test {test_acc:6.2f} train "
              f"{row['train_acc_running']:6.2f} | best {row['best_val_acc']:6.2f}@{es['best_epoch']} wait {es['since']:2d} "
              f"| {train_s:.1f}s + {val_s + test_s:.1f}s | len {row['mean_clause_len']:.1f}", flush=True)
        if epoch >= early["min_epochs"] and es["since"] >= early["patience"]:
            stop = "patience"
        elif epoch >= early["max_epochs"]:
            stop = "max_epochs"
        elif rec["elapsed_s"] >= early["time_cap_h"] * 3600:
            stop = "time_cap"
        if stop:
            c = rec["curve"]
            best = c[es["best_epoch"] - 1]
            rec.update(status="done", stop_reason=stop, best_epoch=es["best_epoch"], best_val_acc=best["val_acc"],
                       test_acc_at_best=best["test_acc"], epochs_run=len(c),
                       commits_to_best=es["best_epoch"] * math.ceil(n_tr / bs), gpu_s_to_best=best["elapsed_s"],
                       test_acc_epoch30=c[29]["test_acc"] if len(c) >= 30 else None, test_acc_last=c[-1]["test_acc"],
                       train_s_per_epoch_mean=float(np.mean([r["train_s"] for r in c])),
                       peak_gpu_mib=max(r["peak_gpu_mib"] for r in c), finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        ref.write_json(rec, out)
        if not smoke and not stop and (epoch % 10 == 0 or STOP.exists()):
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
            wb.summary.update({k: v for k, v in rec.items() if k not in ("curve", "hp", "env", "argv", "early") and v is not None})
            wb.finish()
        except Exception as e:
            print(f"[wandb] finish failed: {e}", flush=True)
    print(f"[{job['tag']}] stop ({stop}) after {epoch} epochs: best val {rec['best_val_acc']:.2f} @ {rec['best_epoch']}, "
          f"test there {rec['test_acc_at_best']:.2f} (reference {cfz.REF['test_acc_at_best']})", flush=True)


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
    ap.add_argument("--only", default="", help="part of a run tag")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device)
    out_dir = cfz.PROG / "results" / "smoke" if a.smoke else cfz.RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    done = failed = 0
    for job in (cfz.smoke_jobs() if a.smoke else cfz.jobs()):
        if a.only not in job["tag"]:
            continue
        if STOP.exists():
            print("STOP file present: exiting", flush=True)
            break
        out, lock = out_dir / f"{job['tag']}.json", out_dir / f"{job['tag']}.lock"
        try:
            if not a.smoke and json.loads(out.read_text()).get("status") in ("done", "oom"):
                continue
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if not claim(lock):
            continue
        try:
            train(job, dev, out, smoke=a.smoke)
            done += 1
        except Stopped:
            print(f"[{job['tag']}] stopped (STOP file); it continues from its checkpoint next time", flush=True)
            break
        except torch.OutOfMemoryError as e:
            failed += 1
            cfz.reference().write_json(dict(tag=job["tag"], status="oom", error=str(e)[:500]), out)
            print(f"[{job['tag']}] OUT OF MEMORY on {a.device}: {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache()
        except Exception as e:
            failed += 1
            print(f"[{job['tag']}] FAILED: {type(e).__name__}: {e}", flush=True)
        finally:
            lock.unlink(missing_ok=True)
    print(f"{done} done, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
