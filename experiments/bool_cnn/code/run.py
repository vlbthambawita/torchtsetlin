"""Run the jobs of one phase: ``python code/run.py main [--only cifar10] [--device cuda:0]``.

One record per job in results/runs/<name>.json (results/smoke/ for the smoke phase). A job is
claimed with a lock file next to its record, so several runners (one per GPU, or several on one
GPU) can share a phase; finished jobs are skipped, so it is safe to restart. An interrupted job
starts again from its first epoch. A file named STOP in the programme folder makes every runner
exit after its current epoch.

W&B: BC_WANDB=1 (default) logs to project BC_WANDB_PROJECT; ``offline`` or ``0`` to change that.
"""
import argparse
import json
import math
import os
import platform
import socket
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import booleanize as E  # noqa: E402
import data as D  # noqa: E402
import models as M  # noqa: E402
from jobs import jobs  # noqa: E402

PROG = Path(__file__).resolve().parent.parent
STOP = PROG / "STOP"


class Stopped(Exception):
    pass


def evaluate(model, enc, x, y, amp, batch=1000):
    model.eval()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            with torch.autocast("cuda", enabled=amp):
                out = model(enc(x[i:i + batch]).contiguous(memory_format=torch.channels_last))
            loss += F.cross_entropy(out.float(), y[i:i + batch], reduction="sum").item()
            correct += (out.argmax(1) == y[i:i + batch]).sum().item()
    return correct / len(x), loss / len(x)


def train(job, device, log=print, wb=None):
    torch.manual_seed(job["seed"])
    gen = torch.Generator(device=device).manual_seed(job["seed"])
    d = D.load(job["dataset"])
    xtr, ytr, xte, yte = (d[k].to(device) for k in ("x_train", "y_train", "x_test", "y_test"))
    if job.get("subset"):
        ntr, nte = job["subset"]
        xtr, ytr, xte, yte = xtr[:ntr], ytr[:ntr], xte[:nte], yte[:nte]
    f = xtr.float() / 255
    stats = dict(mean=f.mean((0, 2, 3)), std=f.std((0, 2, 3)), train=xtr)
    del f
    enc = E.build(job["enc"], stats)
    C = enc(xtr[:2]).shape[1]
    model = M.build(job["model"], C).to(device).to(memory_format=torch.channels_last)
    amp = bool(job["amp"]) and device.type == "cuda"
    decay = [p for p in model.parameters() if p.dim() > 1]
    rest = [p for p in model.parameters() if p.dim() <= 1]
    opt = torch.optim.SGD([dict(params=decay, weight_decay=job["weight_decay"]), dict(params=rest, weight_decay=0.0)],
                          lr=job["lr"], momentum=job["momentum"], nesterov=job["nesterov"])
    B, N = job["batch"], len(xtr)
    steps = job["epochs"] * (N // B)
    warm = max(1, int(job["warmup"] * steps))
    lr_at = lambda s: job["lr"] * ((s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))  # noqa: E731
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    hist, step, t_train = [], 0, 0.0
    for ep in range(1, job["epochs"] + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        perm = torch.randperm(N, device=device, generator=gen)
        tl, tc = torch.zeros((), device=device), torch.zeros((), device=device)
        for i in range(N // B):                                   # the last partial batch is dropped
            idx = perm[i * B:(i + 1) * B]
            xb = enc(D.augment(xtr[idx], job["pad"], job["flip"], gen)).contiguous(memory_format=torch.channels_last)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", enabled=amp):
                out = model(xb)
                loss = F.cross_entropy(out, ytr[idx], label_smoothing=job["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            tl += loss.detach().float()
            tc += (out.argmax(1) == ytr[idx]).sum()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        t_train += dt
        acc, tloss = evaluate(model, enc, xte, yte, amp)
        row = dict(epoch=ep, train_loss=tl.item() / (N // B), train_acc=tc.item() / ((N // B) * B),
                   test_acc=acc, test_loss=tloss, train_s=dt)
        if not math.isfinite(row["train_loss"]):
            raise RuntimeError(f"training loss is not finite at epoch {ep}")
        hist.append(row)
        log(f"    epoch {ep}/{job['epochs']}  train {row['train_acc']:.4f}  test {acc:.4f}  {dt:.1f}s")
        if wb is not None:
            wb.log(row)
        if STOP.exists():
            raise Stopped
    last = hist[-1]
    return dict(test_acc=last["test_acc"], test_loss=last["test_loss"], train_acc=last["train_acc"],
                train_loss=last["train_loss"], best_test_acc_log_only=max(h["test_acc"] for h in hist),
                input_channels=C, parameters=sum(p.numel() for p in model.parameters()),
                train_s_total=t_train, train_s_per_epoch=t_train / len(hist), history=hist)


def wandb_run(job):
    mode = os.environ.get("BC_WANDB", "1")
    if mode == "0" or job["phase"] == "smoke":
        return None
    try:
        import wandb
        return wandb.init(project=os.environ.get("BC_WANDB_PROJECT", "TM_BOOL_CNN"), entity=os.environ.get("BC_WANDB_ENTITY"),
                          name=job["name"], group=f"{job['dataset']}.{job['enc']}", config=job, reinit=True,
                          mode="offline" if mode == "offline" else "online")
    except Exception as e:                                        # W&B must never cost a run
        print(f"    W&B off for this job: {e}", flush=True)
        return None


def claim(lock):
    """Create the lock file. A lock left by a dead process of this host is taken over."""
    me = f"{socket.gethostname()} {os.getpid()}"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, me.encode())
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
    ap.add_argument("phase")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--only", default="", help="substring of the job name")
    ap.add_argument("--force", action="store_true", help="run again and overwrite")
    a = ap.parse_args()
    device = torch.device(a.device)
    out = PROG / "results" / ("smoke" if a.phase == "smoke" else "runs")
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    todo = [j for j in jobs(a.phase) if a.only in j["name"]]
    done = failed = 0
    for k, job in enumerate(todo, 1):
        if STOP.exists():
            print("STOP file present: exiting", flush=True)
            break
        rec, lock = out / f"{job['name']}.json", out / f"{job['name']}.lock"
        if rec.exists() and not a.force:
            continue
        if not claim(lock):
            continue
        print(f"[{k}/{len(todo)}] {job['name']}", flush=True)
        wb = None
        try:
            wb = wandb_run(job)
            res = train(job, device, log=lambda s: print(s, flush=True), wb=wb)
            env = dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                       torch=torch.__version__, python=platform.python_version(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
            tmp = rec.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(job=job, result=res, env=env), indent=1))
            tmp.replace(rec)
            if wb is not None:
                wb.summary.update({k2: v for k2, v in res.items() if k2 != "history"})
            done += 1
        except Stopped:
            print("    stopped (STOP file); the job will start again from its first epoch", flush=True)
            break
        except Exception as e:
            failed += 1
            print(f"    FAILED: {type(e).__name__}: {e}", flush=True)
        finally:
            lock.unlink(missing_ok=True)
            if wb is not None:
                wb.finish()
    print(f"{a.phase}: {done} done, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
