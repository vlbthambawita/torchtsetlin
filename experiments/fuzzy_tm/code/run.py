"""Run the jobs of one phase; one JSON record per job in results/runs/ (results/smoke/ for smoke).

    python code/run.py smoke
    python code/run.py e3 --device cuda:0            # skips finished jobs, safe to restart
    python code/run.py e3 --only proto_mnist --impl proto
    python code/run.py e6 --impl jl                  # CPU timing: run alone on the machine

Several runners can share a phase: a job is claimed with a lock file next to its record.
"""
import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback

import data
import numpy as np
from common import CACHE, HERE, JULIA, RESULTS, TSETLIN_JL, environment, julia_env, write_json
from jobs import jobs


def metrics(y, pred):
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(acc=float((y == pred).mean()), precision=float(p), recall=float(r), f1=float(f))


def summary(acc, train_s, test_s):
    best = int(np.argmax(acc))
    return dict(epochs_acc=[float(a) for a in acc], train_s=[float(t) for t in train_s],
                test_s=[float(t) for t in test_s], best_acc=float(acc[best]), best_epoch=best + 1,
                train_s_median=statistics.median(train_s), test_s_median=statistics.median(test_s))


def arrays(job):
    a = data.load(job["dataset"], job["seed"])
    return data.subset(a, *job["subset"]) if job.get("subset") else a


# ---------------------------------------------------------------------- prototype / torchtsetlin
def _torch_loop(job, device, build, update, predict, stats):
    import torch
    dev = torch.device(device)
    if job.get("threads"):
        torch.set_num_threads(int(job["threads"]))
    xtr, ytr, xte, yte = arrays(job)
    K = int(max(ytr.max(), yte.max())) + 1
    torch.manual_seed(job["seed"])
    X, Y = torch.as_tensor(xtr, dtype=torch.bool).to(dev), torch.as_tensor(ytr).to(dev)
    Xte = torch.as_tensor(xte, dtype=torch.bool).to(dev)
    model = build(xtr.shape[1], K, dev)
    gen = torch.Generator().manual_seed(job["seed"])
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    B = int(job["batch"])
    acc, train_s, test_s, pred = [], [], [], None
    for epoch in range(job["epochs"]):
        perm = torch.randperm(len(X), generator=gen).to(dev)
        sync(); t0 = time.perf_counter()
        for i in range(0, len(X), B):
            idx = perm[i:i + B]
            update(model, X[idx], Y[idx])
        sync(); t1 = time.perf_counter()
        pred = predict(model, Xte).cpu().numpy()
        sync(); t2 = time.perf_counter()
        train_s.append(t1 - t0); test_s.append(t2 - t1); acc.append(float((pred == yte).mean()))
        print(f"    epoch {epoch + 1}/{job['epochs']}  acc {acc[-1]:.4f}  train {t1 - t0:.1f}s  test {t2 - t1:.2f}s",
              flush=True)
    return dict(summary(acc, train_s, test_s), final=metrics(yte, pred), device=str(dev),
                n_train=len(xtr), n_test=len(xte), n_features=int(xtr.shape[1]), n_classes=K,
                **stats(model))


def run_proto(job, device):
    from fuzzy import FuzzyTM
    p = dict(job["params"])
    n = p.pop("clauses")

    def build(F, K, dev):
        return FuzzyTM(F, K, n, device=dev, seed=job["seed"], **p)

    return _torch_loop(job, device, build, lambda m, x, y: m.update(x, y), lambda m, x: m.predict(x),
                       lambda m: dict(literals_per_clause=m.literals_per_clause(), n_clauses_total=m.R))


def run_tt(job, device):
    import torch

    import torchtsetlin as tt
    p = job["params"]
    device = "cpu" if job.get("device") == "cpu" else device

    def build(F, K, dev):
        return tt.TsetlinMachine(F, K, n_clauses=p["clauses"], T=p["T"], s=p["s"],
                                 boost_true_positive=p["boost"], weighted=p["weighted"]).to(dev)

    def update(m, x, y):
        m.train()
        m.update(x, y)

    def predict(m, x):
        m.eval()                                   # empty clauses do not vote when predicting
        with torch.no_grad():
            return torch.cat([m.predict(x[i:i + 4096]) for i in range(0, len(x), 4096)])

    return _torch_loop(job, device, build, update, predict,
                       lambda m: dict(literals_per_clause=float(m.include_count.float().mean()),
                                      n_clauses_total=int(m.ta_state.shape[0])))


def run_lib(job, device):
    """`tt.FuzzyTsetlinMachine` (issue #29). The library keeps the include limit at the midpoint."""
    import torch

    import torchtsetlin as tt
    p = job["params"]
    assert p["include_limit"] * 2 == p["n_states"], "the library model has its include limit at the midpoint"

    def build(F, K, dev):
        return tt.FuzzyTsetlinMachine(F, K, n_clauses=p["clauses"], T=p["T"], s=p["s"], n_states=p["n_states"] // 2,
                                      max_failed_literals=p["LF"], max_included_literals=p["L"]).to(dev)

    def update(m, x, y):
        m.train()
        m.update(x, y, sequential=job["batch"] == 1)

    def predict(m, x):
        m.eval()                                   # empty clauses do not vote when predicting
        with torch.no_grad():
            return torch.cat([m.predict(x[i:i + 4096]) for i in range(0, len(x), 4096)])

    return _torch_loop(job, device, build, update, predict,
                       lambda m: dict(literals_per_clause=float(m.include_count.float().mean()),
                                      n_clauses_total=int(m.ta_state.shape[0])))


# ---------------------------------------------------------------------- Tsetlin.jl
def _julia(args, threads, cwd=None, log=None):
    cmd = [str(JULIA), "-O3", "-t", str(threads)] + args
    out = subprocess.run(cmd, cwd=cwd, env=julia_env(), capture_output=True, text=True)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(out.stdout + "\n--- stderr ---\n" + out.stderr)
    if out.returncode != 0:
        raise RuntimeError(f"julia failed ({out.returncode}): {out.stderr[-2000:]}")
    return out.stdout


def run_jl(job, device):
    import json
    xtr, ytr, xte, yte = arrays(job)
    tmp = CACHE / "tmp" / job["name"]
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        data.pack_words(xtr).tofile(tmp / "x_train.bin")
        data.pack_words(xte).tofile(tmp / "x_test.bin")
        ytr.astype("<i4").tofile(tmp / "y_train.bin")
        yte.astype("<i4").tofile(tmp / "y_test.bin")
        p = job["params"]
        kv = dict(tsetlin=TSETLIN_JL, dir=tmp, out=tmp / "out.json", n_train=len(xtr), n_test=len(xte),
                  features=xtr.shape[1], clauses=p["clauses"], T=p["T"], S=int(p["s"]), L=p["L"], LF=p["LF"],
                  states=p["n_states"], limit=p["include_limit"], epochs=job["epochs"], seed=job["seed"],
                  shuffle=int(job["shuffle"]), index=int(job["index"]), reps=job["reps"])
        t0 = time.perf_counter()
        _julia([str(HERE / "code" / "fptm.jl")] + [f"{k}={v}" for k, v in kv.items()], job["threads"],
               log=HERE / "logs" / f"{job['name']}.log")
        wall = time.perf_counter() - t0
        r = json.loads((tmp / "out.json").read_text())
        pred = np.fromfile(tmp / "pred.bin", dtype="<i4")
        assert abs(float((pred == yte).mean()) - r["acc"][-1]) < 1e-9, "predictions do not match the accuracy"
        return dict(summary(r["acc"], r["train_s"], r["test_s"]), final=metrics(yte, pred), device="cpu",
                    julia_threads=r["threads"], compile_s=r["compile_s"], process_wall_s=wall,
                    predict_plain_s=r["predict_plain_s"], predict_compiled_s=r["predict_compiled_s"],
                    compiled_same_predictions=r["compiled_same_predictions"],
                    literals_per_clause=r["literals_per_clause"], n_clauses_total=r["n_clauses_total"],
                    n_train=len(xtr), n_test=len(xte), n_features=int(xtr.shape[1]),
                    n_classes=int(max(ytr.max(), yte.max())) + 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def parse_example(text):
    """The numbers Tsetlin.jl's own example prints (train! and benchmark)."""
    ep = re.findall(r"#(\d+)\s+Accuracy: ([\d.]+)%\s+Best: ([\d.]+)%\s+Training: ([\d.]+)s\s+Testing: ([\d.]+)s", text)
    out = dict(epochs=len(ep))
    if ep:
        out.update(final_acc=float(ep[-1][1]) / 100, best_acc=float(ep[-1][2]) / 100,
                   train_s_total=sum(float(e[3]) for e in ep), test_s_total=sum(float(e[4]) for e in ep),
                   train_s_median=statistics.median(float(e[3]) for e in ep))
    for key, pat in (("cpu", r"CPU: (.+)"), ("threads", r"Running in (\d+) threads\."),
                     ("predictions_per_s", r"Performance: (\d+) predictions per second"),
                     ("throughput_gb_s", r"Throughput: ([\d.]+) GB/s"),
                     ("benchmark_acc_pct", r"Accuracy: ([\d.]+)%\.\n\n?$"),
                     ("epochs_done_in", r"epochs done in ([\d:]+)")):
        m = re.findall(pat, text)
        if m:
            out[key] = m[-1]
    return out


def run_jl_example(job, device):
    log = HERE / "logs" / f"{job['name']}.log"
    t0 = time.perf_counter()
    text = _julia(["examples/MNIST/mnist.jl"], job["threads"], cwd=TSETLIN_JL, log=log)
    return dict(parse_example(text), process_wall_s=time.perf_counter() - t0, log=str(log.relative_to(HERE)))


IMPL = dict(proto=run_proto, tt=run_tt, lib=run_lib, jl=run_jl, jl_example=run_jl_example)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only", default="", help="substring of the job name")
    ap.add_argument("--impl", default="", help="proto, jl or tt")
    ap.add_argument("--force", action="store_true", help="run again and overwrite")
    a = ap.parse_args()
    out_dir = RESULTS / ("smoke" if a.phase == "smoke" else "runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs(a.phase) if a.only in j["name"] and j["impl"].startswith(a.impl)]
    done = failed = 0
    for k, job in enumerate(todo, 1):
        path, lock = out_dir / f"{job['name']}.json", out_dir / f"{job['name']}.lock"
        if path.exists() and not a.force:
            continue
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue                                # another runner has it
        print(f"[{k}/{len(todo)}] {job['name']}", flush=True)
        try:
            t0 = time.perf_counter()
            rec = IMPL[job["impl"]](job, a.device)
            rec = dict(job=job, env=environment(rec.get("device")), wall_s=time.perf_counter() - t0, **rec)
            write_json(path, rec)
            done += 1
        except KeyboardInterrupt:
            raise
        except Exception:
            failed += 1
            traceback.print_exc()
            (HERE / "logs").mkdir(exist_ok=True)
            (HERE / "logs" / f"{job['name']}.error").write_text(traceback.format_exc())
        finally:
            lock.unlink(missing_ok=True)
    print(f"{a.phase}: {done} done, {failed} failed, {len(todo) - done - failed} skipped (finished or claimed)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
