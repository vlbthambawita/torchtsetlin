"""Second pilot: backprop clause search (ste) with the automata's regularisers put back in.

  tm            TsetlinMachine, Type I/II feedback
  ste           straight-through clauses, cross-entropy (the fitting optimiser)
  ste_margin    the loss is the machine's feedback probabilities: no signal once a class sum reaches T
  ste_typeI     cross-entropy plus a Type I term on the weights: a firing target-class clause is pushed to
                include its True literals ((s-1)/s), other literals and non-firing clauses to forget (1/s),
                weighted by the selection probability (T - v_y) / 2T; weights clamped to [-1, 1]
  ste_both      margin loss plus the Type I term

python hybrid.py probe | grid | screen | main | report  [--data mnist --subset 5000] [--gpu 0] [--shard i/n]
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as tF

import quick as Q
from quick import D, DiffTM, tt

RES = Q.HERE / "results_hybrid"
CLAUSES, SEEDS = 200, (0, 1, 2)
STE = Q.STE
GRID = [(T, s) for T in (10, 15, 25) for s in (3.0, 5.0, 10.0)]
BETAS = (0.01, 0.1, 1.0)
MARGIN_T = (15, 50)


def tensors(name, subset, dev):
    d = D.load(name, val=True)
    d = {k: torch.as_tensor(v).to(dev) for k, v in d.items()}
    if subset:                                   # the first `subset` images of the (already permuted) training split
        d["x_train"], d["y_train"] = d["x_train"][:subset], d["y_train"][:subset]
    return d


def epochs_for(n):                               # the same number of updates as 30 epochs of 55 000, at most 300 epochs
    return int(min(300, max(30, round(30 * 55000 / n / 4))))


def finish(rec, path):
    Q.finish(rec, path)


def run_tm(tag, data, subset, seed, T, s, dev):
    path = RES / f"{tag}.json"
    if path.exists():
        return
    d = tensors(data, subset, dev)
    n = len(d["y_train"])
    torch.manual_seed(seed)
    model = tt.TsetlinMachine(d["x_train"].shape[1], 10, CLAUSES, T=T, s=s).to(dev)
    rec = dict(tag=tag, arm="tm", data=data, n_train=n, seed=seed, T=T, s=s, batch=Q.TM_BATCH, epochs=epochs_for(n), curve=[])
    for epoch in range(1, rec["epochs"] + 1):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, Q.TM_BATCH):
            idx = perm[i:i + Q.TM_BATCH]
            model.update(d["x_train"][idx], d["y_train"][idx])
        rec["curve"].append(Q.tm_row(model, d, epoch))
    finish(rec, path)


def type_i_grad(model, lit, fire, votes, y, T, s):
    """The Type I direction as a gradient on w (descent moves along the feedback), averaged over the batch."""
    C = model.w.shape[0]
    p = (T - votes.gather(1, y[:, None]).clamp(-T, T)) / (2 * T)                     # (B, 1) selection probability
    cls = torch.arange(C, device=y.device) // model.n_clauses
    sel = ((cls[None, :] == y[:, None]) & (model.polarity > 0)[None, :]).to(lit.dtype) * p   # (B, C)
    on, off = sel * fire, sel * (1 - fire)
    up = on.t() @ lit * ((s - 1) / s)                                                 # True literals of firing clauses
    down = (on.t() @ (1 - lit) + off.sum(0)[:, None]) / s                             # everything else forgets
    return -(up - down) / len(y)


def run_ste(tag, data, subset, seed, dev, loss="ce", T=15.0, beta=0.0, s=5.0):
    path = RES / f"{tag}.json"
    if path.exists():
        return
    d = tensors(data, subset, dev)
    n = len(d["y_train"])
    torch.manual_seed(seed)
    model = DiffTM(d["x_train"].shape[1], 10, CLAUSES, clause="ste", temperature=STE["t"], T=T, seed=seed).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=STE["lr"])
    arm = {("ce", False): "ste", ("margin", False): "ste_margin", ("ce", True): "ste_typeI", ("margin", True): "ste_both"}[(loss, beta > 0)]
    rec = dict(tag=tag, arm=arm, data=data, n_train=n, seed=seed, loss=loss, T=T, beta=beta, s=s, **STE, epochs=epochs_for(n), curve=[])
    for epoch in range(1, rec["epochs"] + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, STE["batch"]):
            idx = perm[i:i + STE["batch"]]
            lit = model.literals(d["x_train"][idx])
            co = model.clause_outputs(lit)
            votes = model.votes_from(co)
            obj = model.loss(votes, d["y_train"][idx], loss) + STE["lam"] * model.expected_length()
            opt.zero_grad(set_to_none=True)
            obj.backward()
            if beta:
                with torch.no_grad():
                    model.w.grad.add_(type_i_grad(model, lit, co.detach(), votes.detach(), d["y_train"][idx], T, s), alpha=beta)
            opt.step()
            if beta:
                with torch.no_grad():
                    model.w.clamp_(-1.0, 1.0)
        rec["curve"].append(Q.tm_row(model.to_tsetlin(), d, epoch))
    finish(rec, path)


def key(data, subset):
    return f"{data}{subset or 'full'}"


def best(prefix, by="val_acc"):
    recs = [json.loads(p.read_text()) for p in RES.glob(f"{prefix}*.json")]
    return max(recs, key=lambda r: r[by]) if recs else None


def report():
    recs = [json.loads(p.read_text()) for p in sorted(RES.glob("*.json"))]
    ms = lambda v: f"{np.mean(v):.2f} ± {np.std(v):.2f} ({len(v)})"  # noqa: E731
    out = ["# Hybrid pilot (generated by `python hybrid.py report`)", "",
           f"{CLAUSES} clauses per class, accuracy in % at the best validation epoch, mean ± std (seeds).", ""]
    for phase, title in (("probe", "Probe, seed 0 (Tsetlin machine at T=15, s=5)"), ("main", "Arms at their screened setting")):
        out += [f"## {title}", "", "| Data | Training images | Arm | Setting | Test | Validation | Train | Train minus test | Literals per clause | Best epoch of |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        groups = {}
        for r in recs:
            if r["tag"].startswith(phase + "_"):
                groups.setdefault((r["data"], r["n_train"], r["arm"]), []).append(r)
        for (data, n, arm), rs in sorted(groups.items()):
            g = lambda k: [r[k] for r in rs]  # noqa: E731
            r0 = rs[0]
            setting = f"T={r0['T']:g}, s={r0['s']:g}" + (f", beta={r0['beta']:g}" if r0.get("beta") else "") if arm != "ste" else ""
            out.append(f"| {data} | {n} | {arm} | {setting} | {ms(g('test_acc'))} | {ms(g('val_acc'))} | {ms(g('train_acc'))} | "
                       f"{ms([r['train_acc'] - r['test_acc'] for r in rs])} | {ms(g('mean_clause_len'))} | {ms(g('best_epoch'))} of {r0['epochs']} |")
        out.append("")
    out += ["## Screens, seed 0 (validation decides)", "", "| Data | Training images | Arm | T | s | beta | Validation | Test | Train |", "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['data']} | {r['n_train']} | {r['arm']} | {r['T']:g} | {r['s']:g} | {r.get('beta', '')} | {r['val_acc']:.2f} | {r['test_acc']:.2f} | {r['train_acc']:.2f} |"
            for r in recs if r["tag"].startswith(("grid_", "screen_"))]
    (Q.HERE / "REPORT_hybrid.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["probe", "grid", "screen", "main", "report"])
    ap.add_argument("--data", default="mnist")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.phase == "report":
        return report()
    dev = torch.device(f"cuda:{a.gpu}")
    i, n = map(int, a.shard.split("/"))
    k, ds, sub = key(a.data, a.subset), a.data, a.subset
    jobs = []
    if a.phase == "probe":
        for ds, sub in (("mnist", 1000), ("mnist", 5000), ("fmnist", 0), ("fmnist", 5000)):
            kk = key(ds, sub)
            jobs += [lambda ds=ds, sub=sub, kk=kk: run_tm(f"probe_{kk}_tm", ds, sub, 0, 15, 5.0, dev),
                     lambda ds=ds, sub=sub, kk=kk: run_ste(f"probe_{kk}_ste", ds, sub, 0, dev)]
    elif a.phase == "grid":
        jobs = [lambda T=T, s=s: run_tm(f"grid_{k}_T{T}_s{s:g}", ds, sub, 0, T, s, dev) for T, s in GRID]
    elif a.phase == "screen":                    # after grid: s of the Type I term is the tuned machine's
        s = best(f"grid_{k}_")["s"]
        jobs = [lambda T=T: run_ste(f"screen_{k}_margin_T{T}", ds, sub, 0, dev, loss="margin", T=T) for T in MARGIN_T]
        jobs += [lambda T=T, b=b: run_ste(f"screen_{k}_typeI_T{T}_b{b:g}", ds, sub, 0, dev, T=T, beta=b, s=s) for T in MARGIN_T for b in BETAS]
        jobs += [lambda T=T, b=b: run_ste(f"screen_{k}_both_T{T}_b{b:g}", ds, sub, 0, dev, loss="margin", T=T, beta=b, s=s) for T in MARGIN_T for b in BETAS]
    else:
        g = best(f"grid_{k}_")
        m, t1, bo = best(f"screen_{k}_margin_"), best(f"screen_{k}_typeI_"), best(f"screen_{k}_both_")
        for seed in SEEDS:
            jobs += [lambda seed=seed: run_tm(f"main_{k}_tm_s{seed}", ds, sub, seed, g["T"], g["s"], dev),
                     lambda seed=seed: run_ste(f"main_{k}_ste_s{seed}", ds, sub, seed, dev),
                     lambda seed=seed: run_ste(f"main_{k}_margin_s{seed}", ds, sub, seed, dev, loss="margin", T=m["T"]),
                     lambda seed=seed: run_ste(f"main_{k}_typeI_s{seed}", ds, sub, seed, dev, T=t1["T"], beta=t1["beta"], s=t1["s"]),
                     lambda seed=seed: run_ste(f"main_{k}_both_s{seed}", ds, sub, seed, dev, loss="margin", T=bo["T"], beta=bo["beta"], s=bo["s"])]
    t0 = time.time()
    for job in jobs[i::n]:
        job()
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
