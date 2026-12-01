"""Run the jobs of one phase: ``python code/run.py pilot [--only <part of a tag>] [--device cuda:0]``.

One record per run in results/runs/<tag>.json, mirrored to W&B ``simulamet_mlc/TM_ISING`` (group =
phase; ISING_WANDB=0 turns it off). Lock files let several runners share a phase.

Path A: a library ``TsetlinMachine``; after every ``update()`` one coupling step on the automata.
Path B: ``DiffTM`` (experiments/diff_tm) with the straight-through clause; the coupling energy is
added to the loss. Both report the accuracy of ordinary clauses: the automata, or the thresholded
export. Per epoch: validation and test accuracy and the clause statistics of ``ising.clause_stats``.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "diff_tm" / "code"))    # data.py and difftm.py of experiments/diff_tm
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import ijobs as J  # noqa: E402
import ising as I  # noqa: E402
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
    if os.environ.get("ISING_WANDB", "1") == "0" or job["phase"] == "smoke":
        return None
    try:
        import wandb
        os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
        (PROG / ".cache").mkdir(exist_ok=True)
        run = wandb.init(entity=os.environ.get("ISING_WANDB_ENTITY", "simulamet_mlc"), project="TM_ISING", id=f"ising-{job['tag']}",
                         name=job["tag"], group=job["phase"], job_type=job["phase"],
                         tags=[f"path{job['path']}", job["dataset"], job["kind"], f"c{job['clauses']}"], config=config,
                         resume="allow", dir=str(PROG / ".cache"), settings=wandb.Settings(init_timeout=180, console="off"))
        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")
        return run
    except Exception as e:                                      # tracking must never break training
        print(f"[wandb] off for this run: {type(e).__name__}: {e}", flush=True)
        return None


@torch.no_grad()
def accuracy(lib, x, y, batch=2000):
    return 100 * sum(int((lib.predict(x[i:i + batch]) == y[i:i + batch]).sum()) for i in range(0, len(y), batch)) / len(y)


def train(job, dev, out):
    d = D.load(job["dataset"], val=True)
    n = job.get("subset")
    t = lambda k: torch.as_tensor(d[k][:n] if n else d[k]).to(dev)  # noqa: E731
    xtr, ytr, xva, yva, xte, yte = t("x_train"), t("y_train"), t("x_val"), t("y_val"), t("x_test"), t("y_test")
    K = int(max(d["y_train"].max(), d["y_test"].max())) + 1
    geom, kind, strength = J.GEOM[job["dataset"]], job["kind"], job["strength"]
    assert geom[0] * geom[1] * geom[2] == xtr.shape[1]
    perm = I.pixel_permutation(geom, 0) if job["shuffled"] else None
    torch.manual_seed(job["seed"])
    path_a = job["path"] == "A"
    if path_a:
        extra = dict(max_included_literals=job["budget"]) if job.get("budget") else {}      # the library's soft budget
        model = tt.TsetlinMachine(xtr.shape[1], K, job["clauses"], T=job["T"], s=job["s"], **extra).to(dev)
    else:
        model = DiffTM(xtr.shape[1], K, job["clauses"], clause="ste", temperature=job["t"], seed=job["seed"]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=job["lr"])
    gen = torch.Generator().manual_seed(job["seed"])
    hp = dict({k: v for k, v in job.items() if k not in ("tag", "phase")}, n_features=int(xtr.shape[1]), n_classes=K, n_train=len(ytr))
    rec = dict(tag=job["tag"], phase=job["phase"], hp=hp, env=environment(dev), argv=sys.argv, status="running", curve=[],
               started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    wb = tracker(job, dict(hp, env=rec["env"]))
    bs, n_tr = job["batch"], len(ytr)
    for epoch in range(1, job["epochs"] + 1):
        model.train()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.time()
        perm_idx = torch.randperm(n_tr, generator=gen).to(dev)
        correct = torch.zeros((), device=dev)
        for i in range(0, n_tr, bs):
            idx = perm_idx[i:i + bs]
            if path_a:
                votes = model.update(xtr[idx], ytr[idx])
                if kind != "none":
                    I.coupling_step(model, kind, strength, geom, perm)
            else:
                votes = model(xtr[idx])
                loss = model.loss(votes, ytr[idx]) + job["lam"] * model.expected_length()
                if kind != "none":
                    loss = loss + strength * I.energy(kind, model._ste_mask(), geom, K, perm)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            correct += (votes.detach().argmax(1) == ytr[idx]).sum()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_s = time.time() - t0
        if path_a:
            lib, mask = model.eval(), model.ta_state >= model.n_states
        else:
            lib, mask = model.to_tsetlin(), model.w > 0
        row = dict(epoch=epoch, train_acc_running=100 * float(correct) / n_tr, val_acc=accuracy(lib, xva, yva),
                   test_acc=accuracy(lib, xte, yte), train_s=train_s, **I.clause_stats(mask, geom, K))
        rec["curve"].append(row)
        if wb is not None:
            try:
                wb.log(row)
            except Exception as e:
                print(f"[wandb] log failed: {e}", flush=True)
                wb = None
        print(f"[{job['tag']}] epoch {epoch:3d} train {row['train_acc_running']:6.2f} val {row['val_acc']:6.2f} | len {row['mean_clause_len']:.1f} "
              f"coherence {row['coherence']:.3f} (shuffled {row['coherence_shuffled']:.3f}) contradictory {row['frac_contradictory_clauses']:.3f} "
              f"jaccard {row.get('mean_jaccard', float('nan')):.3f} | {train_s:.1f}s", flush=True)
        if STOP.exists():
            raise KeyboardInterrupt
    last = rec["curve"][-1]
    best = max(rec["curve"], key=lambda r: r["val_acc"])
    rec.update(status="done", finished=time.strftime("%Y-%m-%dT%H:%M:%S"), train_s_per_epoch_mean=float(np.mean([r["train_s"] for r in rec["curve"]])),
               best_epoch=best["epoch"], best_val_acc=best["val_acc"], test_acc_at_best=best["test_acc"],
               **{k: v for k, v in last.items() if k not in ("epoch", "train_s")})
    write(rec, out)
    if wb is not None:
        try:
            wb.summary.update({k: v for k, v in rec.items() if k not in ("curve", "hp", "env", "argv")})
            wb.finish()
        except Exception as e:
            print(f"[wandb] finish failed: {e}", flush=True)
    return lib                                                  # the trained model as a library TsetlinMachine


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
    done = failed = 0
    for job in [j for j in J.jobs(a.phase) if a.only in j["tag"]]:
        if STOP.exists():
            break
        out, lock = out_dir / f"{job['tag']}.json", out_dir / f"{job['tag']}.lock"
        try:
            if a.phase != "smoke" and json.loads(out.read_text()).get("status") == "done":
                continue
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if not claim(lock):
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
    print(f"{a.phase}: {done} done, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
