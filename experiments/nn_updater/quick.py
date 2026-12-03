"""Quick MNIST pilot: is the Tsetlin feedback rule the limit, or the clause representation?

Flat MNIST, 200 clauses per class, 55 000 / 5 000 / 10 000 train / validation / test (the split of
experiments/diff_tm). Every arm ends as an ordinary clause bank evaluated by the library.

  tm        TsetlinMachine, Type I/II feedback on the labels
  tm_kd     the same, labels drawn each epoch from a CNN teacher's softened distribution
  ste       clauses found by backprop (DiffTM straight-through), thresholded
  ste_kd    the same with a distillation loss against the CNN teacher
  handoff   the ste clauses loaded into a TsetlinMachine, then Type I/II feedback continues

python quick.py teacher | grid | main | handoff | report   [--gpu 0] [--shard i/n]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tF

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "diff_tm" / "code"))
import data as D  # noqa: E402
from difftm import DiffTM  # noqa: E402

import torchtsetlin as tt  # noqa: E402

RES, MODELS = HERE / "results", HERE / "models"
CLAUSES, EPOCHS, SEEDS = 200, 30, (0, 1, 2)
STE = dict(lr=0.01, t=0.5, lam=1e-4, batch=128)          # the D1 choice of experiments/diff_tm
TM_BATCH = 50
GRID = [(T, s) for T in (15, 25, 50) for s in (3.0, 5.0, 10.0)]
KD_TAU, KD_ALPHA, TM_KD_TAU = 4.0, 0.5, 3.0
HANDOFF_EPOCHS, MARGINS = 10, (0, 16)


def tensors(dev):
    d = D.load("mnist", val=True)
    return {k: torch.as_tensor(v).to(dev) for k, v in d.items()}


def acc(pred_fn, x, y, batch=5000):
    return 100 * sum(int((pred_fn(x[i:i + batch]) == y[i:i + batch]).sum()) for i in range(0, len(y), batch)) / len(y)


def tm_row(model, d, epoch, **extra):
    model.eval()
    with torch.no_grad():
        row = dict(epoch=epoch, **{f"{k}_acc": acc(model.predict, d[f"x_{k}"], d[f"y_{k}"]) for k in ("train", "val", "test")},
                   mean_clause_len=float(model.include_count.float().mean()), **extra)
    model.train()
    return row


def finish(rec, path):
    best = max(rec["curve"], key=lambda r: (r["val_acc"], -r["epoch"]))
    rec.update(best_epoch=best["epoch"], **{k: best[k] for k in ("train_acc", "val_acc", "test_acc", "mean_clause_len")},
               last={k: rec["curve"][-1][k] for k in ("train_acc", "val_acc", "test_acc", "mean_clause_len")},
               torchtsetlin=tt.__version__, torch=torch.__version__, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))
    print(f"[{rec['tag']}] best val {rec['val_acc']:.2f} at epoch {rec['best_epoch']}: test {rec['test_acc']:.2f} "
          f"train {rec['train_acc']:.2f} len {rec['mean_clause_len']:.1f}", flush=True)


def teacher_logits(dev):
    path = HERE / ".cache" / "teacher.pt"
    if path.exists():
        return torch.load(path, map_location=dev)
    d = tensors(dev)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                        nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64 * 49, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
    img = lambda x: x.float().view(-1, 1, 28, 28)  # noqa: E731
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(5):
        perm = torch.randperm(len(d["y_train"]), device=dev)
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            loss = tF.cross_entropy(net(img(d["x_train"][idx])), d["y_train"][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        out = dict(train_logits=torch.cat([net(img(d["x_train"][i:i + 5000])) for i in range(0, len(d["y_train"]), 5000)]),
                   **{f"{k}_acc": acc(lambda x: net(img(x)).argmax(1), d[f"x_{k}"], d[f"y_{k}"]) for k in ("train", "val", "test")})
    path.parent.mkdir(exist_ok=True)
    torch.save(out, path)
    (RES / "teacher.json").parent.mkdir(exist_ok=True)
    (RES / "teacher.json").write_text(json.dumps({k: v for k, v in out.items() if k.endswith("acc")}, indent=1))
    print("teacher", {k: v for k, v in out.items() if k.endswith("acc")}, flush=True)
    return out


def run_tm(tag, seed, T, s, dev, kd=False, epochs=EPOCHS):
    path = RES / f"{tag}.json"
    if path.exists():
        return
    d = tensors(dev)
    torch.manual_seed(seed)
    model = tt.TsetlinMachine(d["x_train"].shape[1], 10, CLAUSES, T=T, s=s).to(dev)
    probs = tF.softmax(teacher_logits(dev)["train_logits"] / TM_KD_TAU, dim=1) if kd else None
    rec = dict(tag=tag, arm="tm_kd" if kd else "tm", seed=seed, T=T, s=s, batch=TM_BATCH, epochs=epochs, curve=[])
    n = len(d["y_train"])
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        y = torch.multinomial(probs, 1).squeeze(1) if kd else d["y_train"]
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, TM_BATCH):
            idx = perm[i:i + TM_BATCH]
            model.update(d["x_train"][idx], y[idx])
        torch.cuda.synchronize(dev)
        rec["curve"].append(tm_row(model, d, epoch, train_s=time.time() - t0,
                                   **(dict(label_agreement=100 * float((y == d["y_train"]).float().mean())) if kd else {})))
    finish(rec, path)


def run_ste(tag, seed, dev, kd=False):
    path = RES / f"{tag}.json"
    if path.exists():
        return
    d = tensors(dev)
    torch.manual_seed(seed)
    model = DiffTM(d["x_train"].shape[1], 10, CLAUSES, clause="ste", temperature=STE["t"], seed=seed).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=STE["lr"])
    soft = tF.softmax(teacher_logits(dev)["train_logits"] / KD_TAU, dim=1) if kd else None
    rec = dict(tag=tag, arm="ste_kd" if kd else "ste", seed=seed, **STE, epochs=EPOCHS, curve=[],
               **(dict(kd_tau=KD_TAU, kd_alpha=KD_ALPHA) if kd else {}))
    n, best = len(d["y_train"]), -1.0
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, STE["batch"]):
            idx = perm[i:i + STE["batch"]]
            votes = model(d["x_train"][idx])
            loss = tF.cross_entropy(votes, d["y_train"][idx])
            if kd:
                kl = tF.kl_div(tF.log_softmax(votes / KD_TAU, dim=1), soft[idx], reduction="batchmean") * KD_TAU ** 2
                loss = (1 - KD_ALPHA) * loss + KD_ALPHA * kl
            loss = loss + STE["lam"] * model.expected_length()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize(dev)
        row = tm_row(model.to_tsetlin(), d, epoch, train_s=time.time() - t0)     # the thresholded model, by the library
        rec["curve"].append(row)
        if row["val_acc"] > best:
            best = row["val_acc"]
            MODELS.mkdir(exist_ok=True)
            torch.save((model.w.detach() > 0).cpu(), MODELS / f"{tag}.pt")
    finish(rec, path)


def run_handoff(seed, T, s, margin, dev):
    """The ste clauses as the starting point of the automata: included literals `margin` states
    above the boundary, excluded ones `margin` below, then ordinary feedback."""
    tag = f"handoff_m{margin}_s{seed}"
    path = RES / f"{tag}.json"
    if path.exists():
        return
    d = tensors(dev)
    torch.manual_seed(seed)
    model = tt.TsetlinMachine(d["x_train"].shape[1], 10, CLAUSES, T=T, s=s).to(dev)
    N = model.n_states
    inc = torch.load(MODELS / f"ste_s{seed}.pt").to(dev)
    model.ta_state.copy_(torch.where(inc, N + margin, N - 1 - margin).to(model.ta_state.dtype))
    model._refresh_include()
    model.eval()
    with torch.no_grad():
        v = model(d["x_train"][:10000]).float()
        saturated = 100 * float((v.gather(1, d["y_train"][:10000, None]) >= T).float().mean())
    rec = dict(tag=tag, arm=f"handoff_m{margin}", seed=seed, T=T, s=s, batch=TM_BATCH, margin=margin, n_states=N,
               target_sum_at_T_pct=saturated, curve=[tm_row(model, d, 0)])
    n = len(d["y_train"])
    for epoch in range(1, HANDOFF_EPOCHS + 1):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, TM_BATCH):
            idx = perm[i:i + TM_BATCH]
            model.update(d["x_train"][idx], d["y_train"][idx])
        rec["curve"].append(tm_row(model, d, epoch))
    rec["start"] = {k: rec["curve"][0][k] for k in ("train_acc", "val_acc", "test_acc", "mean_clause_len")}
    finish(rec, path)


def chosen():
    recs = [json.loads(p.read_text()) for p in RES.glob("grid_*.json")]
    if len(recs) < len(GRID):
        sys.exit(f"grid: {len(recs)} of {len(GRID)} records")
    b = max(recs, key=lambda r: r["val_acc"])
    return b["T"], b["s"]


def report():
    recs = [json.loads(p.read_text()) for p in sorted(RES.glob("*.json")) if p.name != "teacher.json"]
    ms = lambda v: f"{np.mean(v):.2f} ± {np.std(v):.2f} ({len(v)})"  # noqa: E731
    out = ["# Quick MNIST pilot (generated by `python quick.py report`)", "",
           f"Flat MNIST, {CLAUSES} clauses per class, {EPOCHS} epochs, accuracy in % at the best validation epoch, mean ± std (seeds).", ""]
    if (RES / "teacher.json").exists():
        out += [f"CNN teacher: {json.loads((RES / 'teacher.json').read_text())}", ""]
    out += ["## Tsetlin machine grid, seed 0", "", "| T | s | Validation | Test | Train | Literals per clause |", "|---|---|---|---|---|---|"]
    out += [f"| {r['T']} | {r['s']} | {r['val_acc']:.2f} | {r['test_acc']:.2f} | {r['train_acc']:.2f} | {r['mean_clause_len']:.1f} |"
            for r in recs if r["tag"].startswith("grid_")]
    out += ["", "## Arms", "", "| Arm | Test | Validation | Train | Train minus test | Literals per clause |", "|---|---|---|---|---|---|"]
    for arm in ("tm", "tm_kd", "ste", "ste_kd"):
        rs = [r for r in recs if r["arm"] == arm and not r["tag"].startswith("grid_")]
        if rs:
            g = lambda k: [r[k] for r in rs]  # noqa: E731
            out.append(f"| {arm} | {ms(g('test_acc'))} | {ms(g('val_acc'))} | {ms(g('train_acc'))} | "
                       f"{ms([r['train_acc'] - r['test_acc'] for r in rs])} | {ms(g('mean_clause_len'))} |")
    out += ["", "## Handoff: ste clauses, then Type I/II feedback (test accuracy)", "",
            "| Margin (states) | Start | After 1 epoch | After 10 epochs | Start literals | End literals | Target sum already at T (%) |", "|---|---|---|---|---|---|---|"]
    for m in MARGINS:
        rs = [r for r in recs if r["arm"] == f"handoff_m{m}"]
        if rs:
            c = lambda e, k="test_acc": [r["curve"][e][k] for r in rs]  # noqa: E731
            out.append(f"| {m} | {ms(c(0))} | {ms(c(1))} | {ms(c(-1))} | {ms(c(0, 'mean_clause_len'))} | {ms(c(-1, 'mean_clause_len'))} | "
                       f"{ms([r['target_sum_at_T_pct'] for r in rs])} |")
    (HERE / "REPORT.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["teacher", "grid", "main", "handoff", "report"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.phase == "report":
        return report()
    dev = torch.device(f"cuda:{a.gpu}")
    i, n = map(int, a.shard.split("/"))
    if a.phase == "teacher":
        teacher_logits(dev)
    elif a.phase == "grid":
        for T, s in GRID[i::n]:
            run_tm(f"grid_T{T}_s{s:g}", 0, T, s, dev)
    elif a.phase == "main":
        T, s = chosen()
        jobs = [(arm, seed) for seed in SEEDS for arm in ("tm", "tm_kd", "ste", "ste_kd")]
        for arm, seed in jobs[i::n]:
            if arm.startswith("tm"):
                run_tm(f"{arm}_s{seed}", seed, T, s, dev, kd=arm == "tm_kd")
            else:
                run_ste(f"{arm}_s{seed}", seed, dev, kd=arm == "ste_kd")
    else:
        T, s = chosen()
        for seed, m in [(seed, m) for seed in SEEDS for m in MARGINS][i::n]:
            run_handoff(seed, T, s, m, dev)


if __name__ == "__main__":
    main()
