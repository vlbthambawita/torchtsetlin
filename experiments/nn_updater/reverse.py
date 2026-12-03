"""Third pilot, the reverse hybrid: the automata and the Type I/II rule stay, a network only
decides which clauses receive feedback on which example (`_select_feedback`).

  ce       the feedback probability is the cross-entropy error of the class sums: 1 - softmax(v / tau)_y
           for the target class and for one other class drawn in proportion to its softmax share
  soft     a CNN teacher (trained on the same images) sets a target sum per class, T (2 q_k - 1) with q the
           teacher's softened distribution; feedback in proportion to the distance to that target
  assign   a clause bank found by backprop (ste, same images) says which examples each clause owns:
           Type I reaches a clause only on examples where the ste clause at the same index fires

python reverse.py screen | main | report  [--data mnist --subset 5000] [--gpu 0] [--shard i/n]
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tF

import hybrid as H
import quick as Q
from quick import DiffTM, tt

RES = Q.HERE / "results_reverse"
CLAUSES, SEEDS = H.CLAUSES, H.SEEDS
CE_TAU, SOFT_TAU = (2.0, 5.0, 10.0), (2.0, 4.0)


class SelTM(tt.TsetlinMachine):
    """TsetlinMachine with another feedback selection. `side` holds per-training-example tensors,
    `idx` the indices of the batch being updated."""
    mode, tau, side, idx = "ce", 5.0, None, None

    def _select_feedback(self, votes, y, clause_out):
        B, K, n, dev = votes.shape[0], self.n_classes, self.n_clauses, votes.device
        yc = y.view(B, 1)
        if self.mode == "ce":
            p = tF.softmax(votes.float() / self.tau, dim=1)
            err = 1.0 - p.gather(1, yc)
            nc = torch.multinomial(p.scatter(1, yc, 0.0) + 1e-8, 1)
            p_tgt, p_neg = err, err
        else:
            nc = ((y + torch.randint(1, K, (B,), device=dev)) % K).view(B, 1)
            if self.mode == "soft":
                assert len(self.idx) == B
                target = self.T * (2.0 * self.side[self.idx] - 1.0)                  # (B, K) target sums
                gap = (target - votes.float()) / (2.0 * self.T)
                p_tgt, p_neg = gap.gather(1, yc).clamp(0, 1), (-gap.gather(1, nc)).clamp(0, 1)
            else:
                p_tgt = (self.T - votes.gather(1, yc)) / (2.0 * self.T)
                p_neg = (self.T + votes.gather(1, nc)) / (2.0 * self.T)
        p_class = torch.zeros(B, K, device=dev).scatter_(1, yc, p_tgt.float()).scatter_(1, nc, p_neg.float())
        selected = torch.rand(B, K, n, device=dev) < p_class.unsqueeze(2)
        is_tgt = torch.zeros(B, K, dtype=torch.bool, device=dev).scatter_(1, yc, True)
        is_neg = torch.zeros_like(is_tgt).scatter_(1, nc, True)
        positive = (self.clause_polarity.view(K, n) > 0).unsqueeze(0)
        type_i = (selected & ((is_tgt.unsqueeze(2) & positive) | (is_neg.unsqueeze(2) & ~positive))).view(B, -1)
        type_ii = (selected & ((is_tgt.unsqueeze(2) & ~positive) | (is_neg.unsqueeze(2) & positive))).view(B, -1)
        if self.mode == "assign":
            assert len(self.idx) == B
            type_i = type_i & self.side[self.idx]
        return type_i, type_ii, None


def cnn_teacher(d, dev, tau):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                        nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64 * 49, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
    img = lambda x: x.float().view(-1, 1, 28, 28)  # noqa: E731
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    n = len(d["y_train"])
    for _ in range(max(5, min(30, 275000 // n))):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            loss = tF.cross_entropy(net(img(d["x_train"][idx])), d["y_train"][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        logits = torch.cat([net(img(d["x_train"][i:i + 5000])) for i in range(0, n, 5000)])
        test = Q.acc(lambda x: net(img(x)).argmax(1), d["x_test"], d["y_test"])
    return tF.softmax(logits / tau, dim=1), dict(teacher="cnn", teacher_test_acc=test)


def ste_teacher(d, dev, seed, epochs):
    """Firing pattern (n_train, C) of the thresholded ste clause bank at its best validation epoch."""
    torch.manual_seed(seed)
    model = DiffTM(d["x_train"].shape[1], 10, CLAUSES, clause="ste", temperature=H.STE["t"], seed=seed).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=H.STE["lr"])
    n, best, keep = len(d["y_train"]), -1.0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, H.STE["batch"]):
            idx = perm[i:i + H.STE["batch"]]
            loss = tF.cross_entropy(model(d["x_train"][idx]), d["y_train"][idx]) + H.STE["lam"] * model.expected_length()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        v = Q.acc(model.to_tsetlin().predict, d["x_val"], d["y_val"])
        if v > best:
            best, keep = v, model.w.detach().clone()
    model.w.data.copy_(keep)
    fire = torch.cat([model.hard_clause_outputs(d["x_train"][i:i + 2000]) for i in range(0, n, 2000)])
    lib = model.to_tsetlin()
    return fire, dict(teacher="ste", teacher_test_acc=Q.acc(lib.predict, d["x_test"], d["y_test"]), teacher_val_acc=best,
                      teacher_fire_rate=float(fire.float().mean()))


def run(tag, data, subset, seed, mode, T, s, dev, tau=None):
    path = RES / f"{tag}.json"
    if path.exists():
        return
    d = H.tensors(data, subset, dev)
    n, epochs = len(d["y_train"]), H.epochs_for(len(d["y_train"]))
    side, info = None, {}
    if mode == "soft":
        side, info = cnn_teacher(d, dev, tau)
    elif mode == "assign":
        side, info = ste_teacher(d, dev, seed, epochs)
    torch.manual_seed(seed)
    model = SelTM(d["x_train"].shape[1], 10, CLAUSES, T=T, s=s).to(dev)
    model.mode, model.tau, model.side, model.cuda_graphs = mode, tau, side, False
    rec = dict(tag=tag, arm=mode, data=data, n_train=n, seed=seed, T=T, s=s, tau=tau, batch=Q.TM_BATCH, epochs=epochs, curve=[], **info)
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, Q.TM_BATCH):
            model.idx = perm[i:i + Q.TM_BATCH]
            model.update(d["x_train"][model.idx], d["y_train"][model.idx])
        rec["curve"].append(Q.tm_row(model, d, epoch))
    Q.finish(rec, path)


def best(prefix):
    recs = [json.loads(p.read_text()) for p in RES.glob(f"{prefix}*.json")]
    return max(recs, key=lambda r: r["val_acc"])


def tm_setting(k):
    recs = [json.loads(p.read_text()) for p in H.RES.glob(f"grid_{k}_*.json")]
    b = max(recs, key=lambda r: r["val_acc"])
    return b["T"], b["s"]


def report():
    recs = [json.loads(p.read_text()) for p in sorted(RES.glob("main_*.json"))]
    recs += [json.loads(p.read_text()) for p in sorted(H.RES.glob("main_*.json")) if "_tm_s" in p.name or "_ste_s" in p.name]
    ms = lambda v: f"{np.mean(v):.2f} ± {np.std(v):.2f} ({len(v)})"  # noqa: E731
    out = ["# Reverse hybrid pilot (generated by `python reverse.py report`)", "",
           f"{CLAUSES} clauses per class, accuracy in % at the best validation epoch, mean ± std (seeds). `tm` and `ste` are the records of `hybrid.py`.", "",
           "| Data | Training images | Arm | Setting | Test | Validation | Train | Train minus test | Literals per clause | Teacher test |", "|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for r in recs:
        groups.setdefault((r["data"], r["n_train"], r["arm"]), []).append(r)
    for (data, n, arm), rs in sorted(groups.items()):
        g = lambda k: [r[k] for r in rs]  # noqa: E731
        r0 = rs[0]
        setting = "" if arm == "ste" else f"T={r0['T']:g}, s={r0['s']:g}" + (f", tau={r0['tau']:g}" if r0.get("tau") else "")
        teacher = ms(g("teacher_test_acc")) if "teacher_test_acc" in r0 else ""
        out.append(f"| {data} | {n} | {arm} | {setting} | {ms(g('test_acc'))} | {ms(g('val_acc'))} | {ms(g('train_acc'))} | "
                   f"{ms([r['train_acc'] - r['test_acc'] for r in rs])} | {ms(g('mean_clause_len'))} | {teacher} |")
    out += ["", "## Screens, seed 0 (validation decides)", "", "| Data | Training images | Arm | T | s | tau | Validation | Test | Train |", "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['data']} | {r['n_train']} | {r['arm']} | {r['T']:g} | {r['s']:g} | {r['tau']} | {r['val_acc']:.2f} | {r['test_acc']:.2f} | {r['train_acc']:.2f} |"
            for r in (json.loads(p.read_text()) for p in sorted(RES.glob("screen_*.json")))]
    (Q.HERE / "REPORT_reverse.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["screen", "main", "report"])
    ap.add_argument("--data", default="mnist")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.phase == "report":
        return report()
    dev = torch.device(f"cuda:{a.gpu}")
    i, n = map(int, a.shard.split("/"))
    k, ds, sub = H.key(a.data, a.subset), a.data, a.subset
    T, s = tm_setting(k)
    if a.phase == "screen":                      # ce: T = 100 only bounds the sums, tau is its knob
        jobs = [lambda t=t: run(f"screen_{k}_ce_tau{t:g}", ds, sub, 0, "ce", 100, s, dev, tau=t) for t in CE_TAU]
        jobs += [lambda t=t: run(f"screen_{k}_soft_tau{t:g}", ds, sub, 0, "soft", T, s, dev, tau=t) for t in SOFT_TAU]
    else:
        ce, so = best(f"screen_{k}_ce_"), best(f"screen_{k}_soft_")
        jobs = []
        for seed in SEEDS:
            jobs += [lambda seed=seed: run(f"main_{k}_ce_s{seed}", ds, sub, seed, "ce", 100, s, dev, tau=ce["tau"]),
                     lambda seed=seed: run(f"main_{k}_soft_s{seed}", ds, sub, seed, "soft", T, s, dev, tau=so["tau"]),
                     lambda seed=seed: run(f"main_{k}_assign_s{seed}", ds, sub, seed, "assign", T, s, dev)]
    t0 = time.time()
    for job in jobs[i::n]:
        job()
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
