"""The missing checks on flat CIFAR-10 (plan: torchtsetlin_plans/experiments/Ising_TM/PLAN_cifar10_missing.md).

    python code/missing.py list   <phase>
    python code/missing.py run    <phase> [--only <part of a tag>] [--device cuda:0]   # runners share the list (lock files)
    python code/missing.py choose <phase>          # reads the finished phase, writes what the next one runs
    python code/missing.py price  [--device cuda:0]   # 50 batches per arm: seconds per epoch and peak memory (not results)
    python code/missing.py report                  # REPORT_cifar_missing.md, figures/missing/

Phases, each built from the choice of the one before:
    lock    C1  lock-in map: each coupling alone at a grid of constant strengths, both paths, seed 0
    anneal  C2  schedules (short decay, long decay, delayed onset) at the working and the next strength
    ctrl    C3  mechanism: shuffled neighbourhood, symmetric field, boundary control, gated coupling,
                generic regularisers, combined couplings, saturated include weights
    conf    C4  seeds 1 to 3 of the baseline, the arms that passed and their controls

One setting: 1 000 clauses per class, 3-level colour thermometer (9 216 features), 45 000 / 5 000 / 10 000,
augmentation (crop after padding 4, flip). Path A: ``TsetlinMachine`` (T 25, s 10, literal budget 32,
batch 64) with ``ising.step`` after every ``update()``. Path B: ``DiffTM`` with the ``ste`` clause
(lr 0.01, temperature 0.5, sparsity penalty 1e-4, batch 128) with the coupling energy in the loss.
Every run: early stopping (any improvement of the validation accuracy restarts the patience of 75
epochs), validation and test on ordinary clauses, activation maps of 8 test images and per-class
occupancy maps at epoch 1, every 20 epochs and at the best epoch, a checkpoint every 10 epochs.
W&B: project TM_ISING, group miss_<phase>.   ISING_TINY=1: a dry run of everything in a few minutes.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "diff_tm" / "code"))
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import ijobs as J  # noqa: E402
import ising as I  # noqa: E402
import run as R  # noqa: E402
from difftm import DiffTM  # noqa: E402

import torchtsetlin as tt  # noqa: E402
from torchtsetlin import interpret  # noqa: E402

TINY = os.environ.get("ISING_TINY") == "1"
OUT = J.PROG / "results" / "missing"
GEOM, K = (9, 32, 32), 10
EARLY = dict(patience=75, min_epochs=75, max_epochs=2000, time_cap_h=240.0)
MAP_EVERY, N_MAPS, CKPT_EVERY, CLAUSES = 20, 8, 10, 1000
SET = {"A": dict(T=25, s=10.0, budget=32, batch=64), "B": dict(lr=0.01, t=0.5, lam=1e-4, batch=128)}
GRID = {"spatial": (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1), "diversity": (0.01, 0.03, 0.1, 0.3, 1.0)}
C2_SCHEDULES = ("decay_short", "decay_long", "delayed")
CONTRADICTION = 0.1            # its strength in the combinations (the middle pilot value; no strength changed accuracy there)
DROP_CLAUSE, S_GRID, LAM_GRID = (0.1, 0.25), (3.0, 5.0), (1e-3, 3e-3)
TUNE_SEED, CONF_SEEDS = 0, (1, 2, 3)
G1_PP, G2_PP, G3_PP, LOCK_PP, MAX_CONF = 1.0, 1.0, 1.0, 2.0, 4          # the gates of plan section 6
PHASES = ("lock", "anneal", "ctrl", "conf")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
if TINY:
    OUT = J.PROG / "results" / "smoke" / "missing"
    EARLY, MAP_EVERY, CKPT_EVERY, CLAUSES = dict(patience=2, min_epochs=3, max_epochs=5, time_cap_h=1.0), 2, 2, 20
    GRID = {"spatial": (1e-3, 1e-2), "diversity": (0.1, 1.0)}
    G1_PP = G3_PP = LOCK_PP = 1e9                                        # every gate open: all four phases get jobs
    CONF_SEEDS = (1, 2)


# ---------------------------------------------------------------------------- jobs
def term(kind, rate, schedule="constant", shuffled=False, norm="row"):
    return dict(kind=kind, rate=float(rate), schedule=schedule, shuffled=shuffled, norm=norm)


def arm_name(spec):
    parts = []
    for t in spec.get("terms", ()):
        parts.append(t["kind"] + ("-shuf" if t["shuffled"] else "") + ("-sym" if t["norm"] == "sym" else "") + f"_j{t['rate']:g}"
                     + ("" if t["schedule"] == "constant" else "_" + t["schedule"].replace("_", "")))
    name = "+".join(parts) or "base"
    name += "_gated" if spec.get("gated") else ""
    for k, lab in (("budget", "budget"), ("s", "s"), ("drop_clause", "dropc"), ("lam", "lam")):
        if k in spec:
            name += f"_{lab}{spec[k]:g}"
    name += "_sigback" if spec.get("ste_backward") == "sigmoid" else ""
    return name + ("_clipw" if spec.get("clip_w") else "")


def mk(phase, path, seed, spec, H=None):
    """A run: ``spec`` holds what differs from the baseline of the path (terms, gated, exact, budget, s,
    drop_clause, lam, ste_backward, clip_w). ``H``: the horizon of the schedules, in epochs."""
    spec = dict(spec, terms=[dict(t) for t in spec.get("terms", ())])
    return dict(tag=f"{path}_{arm_name(spec)}_s{seed}", phase=phase, path=path, seed=seed, H=H, spec=spec)


def rec_of(tag):
    try:
        r = json.loads((OUT / "runs" / f"{tag}.json").read_text())
        return r if r.get("status") == "done" else None
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def choice(phase):
    try:
        return json.loads((OUT / f"choice_{phase}.json").read_text())
    except FileNotFoundError:
        return None


def lock():
    out = []
    for path in ("A", "B"):
        out.append(mk("lock", path, TUNE_SEED, {}))
        out += [mk("lock", path, TUNE_SEED, dict(terms=[term(kind, j)])) for kind in GRID for j in GRID[kind]]
    return out


def choose_lock():
    """Per path and coupling: the lock-in strength (the first grid point whose share of included
    literals at the end leaves the range the baseline went through *and* whose best validation
    accuracy is more than 2 pp below the baseline), the working strength (best validation accuracy
    below it), the next grid point above the working strength, and gate G1."""
    ch = {}
    for path in ("A", "B"):
        base = rec_of(mk("lock", path, TUNE_SEED, {})["tag"])
        if base is None:
            raise SystemExit(f"the {path} baseline of phase lock has not finished")
        lo, hi = (f([r["order_included"] for r in base["curve"]]) for f in (min, max))
        ch[path] = dict(H=base["at_best"]["epoch"], base_val=base["at_best"]["val_acc"], kinds={})
        for kind, grid in GRID.items():
            runs = [(j, rec_of(mk("lock", path, TUNE_SEED, dict(terms=[term(kind, j)]))["tag"])) for j in grid]
            if any(r is None for _, r in runs):
                raise SystemExit(f"phase lock is not complete: {path} {kind}")
            locked = [not lo <= r["curve"][-1]["order_included"] <= hi and r["at_best"]["val_acc"] < base["at_best"]["val_acc"] - LOCK_PP
                      for _, r in runs]
            first = locked.index(True) if True in locked else len(runs)
            usable = runs[:first] or runs[:1]
            jstar, rstar = max(usable, key=lambda t: t[1]["at_best"]["val_acc"])
            above = [j for j in grid if j > jstar]
            ch[path]["kinds"][kind] = dict(lock_in=runs[first][0] if first < len(runs) else None, working=jstar, next=above[0] if above else None,
                                           working_val=rstar["at_best"]["val_acc"],
                                           g1=bool(rstar["at_best"]["val_acc"] >= base["at_best"]["val_acc"] - G1_PP))
    return ch


def anneal():
    ch = choice("lock")
    out = []
    for path in ("A", "B") if ch else ():
        for kind, c in ch[path]["kinds"].items():
            if c["g1"]:
                out += [mk("anneal", path, TUNE_SEED, dict(terms=[term(kind, j, sched)]), H=ch[path]["H"])
                        for j in (c["working"], c["next"]) if j is not None for sched in C2_SCHEDULES]
    return out


def choose_anneal():
    """Per path and coupling that passed G1: the best (strength, schedule) by validation accuracy among
    the constant runs of C1 at the two strengths and the scheduled runs of C2, and gate G2."""
    lk = choice("lock")
    ch = {}
    for path in ("A", "B"):
        ch[path] = dict(H=lk[path]["H"], base_val=lk[path]["base_val"], kinds={})
        for kind, c in lk[path]["kinds"].items():
            if not c["g1"]:
                continue
            cand = []
            for j in (c["working"], c["next"]):
                for sched in ("constant",) + C2_SCHEDULES if j is not None else ():
                    r = rec_of(mk("lock" if sched == "constant" else "anneal", path, TUNE_SEED, dict(terms=[term(kind, j, sched)]), H=lk[path]["H"])["tag"])
                    if r is None:
                        raise SystemExit(f"phase anneal is not complete: {path} {kind} {j:g} {sched}")
                    cand.append((r["at_best"]["val_acc"], j, sched, r["at_best"]["mean_clause_len"]))
            best = max(cand)
            const = max(v for v, _, s, _ in cand if s == "constant")
            ch[path]["kinds"][kind] = dict(rate=best[1], schedule=best[2], val=best[0], clause_len=best[3], best_constant_val=const,
                                           g2=bool(best[2] != "constant" and best[0] >= const + G2_PP))
    return ch


def ctrl_specs(path, ch):
    """The arms of C3 for one path: ``(role, spec)``; role = candidate | control | generic | m9."""
    kinds = ch[path]["kinds"]
    bt = lambda kind, **kw: term(kind, kinds[kind]["rate"], kinds[kind]["schedule"], **kw)  # noqa: E731
    out = []
    if "spatial" in kinds:
        out.append(("control", dict(terms=[bt("spatial", shuffled=True)])))
        out.append(("candidate", dict(terms=[bt("spatial", norm="sym")], exact=path == "B")))
        out.append(("control", dict(terms=[term("boundary", kinds["spatial"]["rate"], kinds["spatial"]["schedule"])])))
    if path == "A":
        out += [("candidate", dict(terms=[bt(k)], gated=True)) for k in kinds]
        out += [("generic", dict(drop_clause=p)) for p in DROP_CLAUSE]
        for b in sorted({max(2, round(kinds[k]["clause_len"])) for k in kinds}):          # the coupled clause lengths as a literal budget
            if b != SET["A"]["budget"]:
                out.append(("generic", dict(budget=b)))
        out += [("generic", dict(s=s)) for s in S_GRID]
    else:
        out += [("generic", dict(lam=lam)) for lam in LAM_GRID]
    if "spatial" in kinds and "diversity" in kinds:
        out.append(("candidate", dict(terms=[bt("spatial"), bt("diversity")])))
    if path == "B" and "diversity" in kinds:
        out.append(("candidate", dict(terms=[bt("diversity"), term("contradiction", CONTRADICTION)])))
    if "spatial" in kinds and "diversity" in kinds:
        out.append(("candidate", dict(terms=[bt("spatial"), bt("diversity"), term("contradiction", CONTRADICTION)])))
    if path == "B":                                                                       # M9: weights outside the clipped identity
        best = max(kinds, key=lambda k: kinds[k]["val"]) if kinds else None
        for fix in (dict(ste_backward="sigmoid"), dict(clip_w=True)):
            out.append(("m9", fix))
            if best:
                out.append(("m9", dict(fix, terms=[bt(best)])))
    return out


def ctrl():
    ch = choice("anneal")
    return [mk("ctrl", path, TUNE_SEED, spec, H=ch[path]["H"]) for path in ("A", "B") for _, spec in ctrl_specs(path, ch)] if ch else []


def choose_ctrl():
    """Gate G3 per path: a coupled arm goes to C4 if its validation accuracy is at least 1 pp above the
    baseline, above the generic regulariser nearest in clause length and, with a spatial term, above
    the shuffled control. At most four per path; if none passes, the best arm alone (a null result
    with an interval)."""
    an = choice("anneal")
    ch = {}
    for path in ("A", "B"):
        H, base_val = an[path]["H"], an[path]["base_val"]

        def get(phase, spec, path=path, H=H):
            r = rec_of(mk(phase, path, TUNE_SEED, spec, H=H)["tag"])
            if r is None:
                raise SystemExit(f"phase {phase} is not complete: {path} {arm_name(spec)}")
            return r["at_best"]

        cand = []
        for kind, c in an[path]["kinds"].items():
            sp = dict(terms=[term(kind, c["rate"], c["schedule"])])
            cand.append((sp, get("lock" if c["schedule"] == "constant" else "anneal", sp)))
        specs = ctrl_specs(path, an)
        cand += [(sp, get("ctrl", sp)) for role, sp in specs if role == "candidate"]
        generic = [(sp, get("ctrl", sp)) for role, sp in specs if role == "generic"]
        shuf = next(((sp, get("ctrl", sp)) for role, sp in specs if role == "control" and sp["terms"][0]["shuffled"]), None)
        rows = []
        for sp, b in cand:
            near = min(generic, key=lambda g: abs(math.log(max(g[1]["mean_clause_len"], 1e-9) / max(b["mean_clause_len"], 1e-9))))
            spatial = any(t["kind"] == "spatial" for t in sp["terms"])
            ok = b["val_acc"] >= base_val + G3_PP and b["val_acc"] > near[1]["val_acc"] and (not spatial or b["val_acc"] > shuf[1]["val_acc"])
            rows.append(dict(spec=sp, val=b["val_acc"], clause_len=b["mean_clause_len"], matched=near[0], matched_val=near[1]["val_acc"],
                             matched_len=near[1]["mean_clause_len"], shuffled=shuf[0] if spatial else None, g3=bool(ok)))
        rows.sort(key=lambda r: -r["val"])
        passed = [r for r in rows if r["g3"]][:MAX_CONF]
        ch[path] = dict(H=H, base_val=base_val, arms=passed or rows[:1], any_passed=bool(passed), all=rows)
    return ch


def conf():
    ch = choice("ctrl")
    out, seen = [], set()
    for path in ("A", "B") if ch else ():
        specs = [{}] + [s for a in ch[path]["arms"] for s in (a["spec"], a["matched"], a["shuffled"]) if s is not None]
        for seed in CONF_SEEDS:
            for sp in specs:
                j = mk("conf", path, seed, sp, H=ch[path]["H"])
                if j["tag"] not in seen:
                    seen.add(j["tag"])
                    out.append(j)
    return out


JOBS = dict(lock=lock, anneal=anneal, ctrl=ctrl, conf=conf)
CHOOSE = dict(lock=choose_lock, anneal=choose_anneal, ctrl=choose_ctrl)


# ---------------------------------------------------------------------------- model, evaluation, maps
def build(job, F, dev):
    sp = job["spec"]
    if job["path"] == "A":
        a = SET["A"]
        return tt.TsetlinMachine(F, K, CLAUSES, T=max(2, round(a["T"] * CLAUSES / 1000)), s=sp.get("s", a["s"]),
                                 max_included_literals=sp.get("budget", a["budget"]), drop_clause_p=sp.get("drop_clause", 0.0)).to(dev)
    return DiffTM(F, K, CLAUSES, clause="ste", temperature=SET["B"]["t"], ste_backward=sp.get("ste_backward", "identity"), seed=job["seed"]).to(dev)


def strengths(job, epoch):
    """The terms of this epoch, with the schedule applied to the rates."""
    return [dict(t, rate=t["rate"] * I.schedule_factor(t["schedule"], epoch, job["H"] or 1)) for t in job["spec"].get("terms", ())]


@torch.no_grad()
def evaluate(lib, x, y, sharing=False, batch=1000):
    """On ordinary clauses: accuracy (%), firing clauses per example, share of clauses that fire at
    least once, share of examples on which no positive clause of the true class fires (``uncovered``)
    and, with ``sharing``, the mean Jaccard overlap of the firing patterns of two positive clauses of
    a class over the examples of that class (``cofiring``)."""
    per = lib.n_clauses_total // K
    G = (per + 1) // 2
    ok, fired, uncovered = 0, 0.0, 0
    ever = torch.zeros(lib.n_clauses_total, dtype=torch.bool, device=x.device)
    inter = torch.zeros(K, G, G, device=x.device)
    for i in range(0, len(y), batch):
        xb, yb = x[i:i + batch], y[i:i + batch]
        ok += int((lib.predict(xb) == yb).sum())
        f = lib.evaluate_clauses(xb) > 0
        fired += float(f.sum())
        ever |= f.any(dim=0)
        own = f.view(len(yb), K, per)[torch.arange(len(yb), device=x.device), yb.long(), :G]
        uncovered += int((~own.any(dim=1)).sum())
        if sharing:
            for k in range(K):
                o = own[yb == k].float()
                inter[k] += o.t() @ o
    out = dict(acc=100 * ok / len(y), firing_clauses_per_example=fired / len(y), frac_clauses_firing=float(ever.float().mean()),
               frac_uncovered=uncovered / len(y))
    if sharing:
        n = inter.diagonal(dim1=1, dim2=2)
        union = n.unsqueeze(2) + n.unsqueeze(1) - inter
        pair = ~torch.eye(G, dtype=torch.bool, device=x.device).expand_as(inter) & (union > 0)
        out["cofiring"] = float((inter / union.clamp(min=1))[pair].mean()) if bool(pair.any()) else 0.0
    return out


@torch.no_grad()
def activation_maps(lib, x):
    """(n, 32, 32): firing positive clauses of the predicted class that need a bit of the pixel on, minus off."""
    imp = interpret.local_feature_importance(lib, x, normalize=False)
    F = imp.shape[1] // 2
    return (imp[:, :F] - imp[:, F:]).reshape(-1, *GEOM).sum(1).cpu().numpy(), lib.predict(x).cpu().numpy()


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("evidence", ["#257de0", "#efefef", "#d9483b"])      # diverging, neutral midpoint


def map_figure(images, maps, preds, labels, occ, title):
    """Row 1: the test images. Row 2: the activation map of each prediction. Row 3: occupancy per class."""
    plt = _plt()
    n = max(len(images), len(occ))
    fig, axes = plt.subplots(3, n, figsize=(1.5 * n, 5.3), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k in range(len(images)):
        axes[0][k].imshow(images[k], interpolation="nearest")
        axes[0][k].set_title(f"true: {CLASSES[labels[k]]}", fontsize=7)
        v = max(1.0, float(np.abs(maps[k]).max()))
        axes[1][k].imshow(maps[k], cmap=_cmap(), vmin=-v, vmax=v, interpolation="nearest")
        axes[1][k].set_title(f"{CLASSES[preds[k]]} ({'correct' if preds[k] == labels[k] else 'wrong'})", fontsize=7)
    for k in range(len(occ)):
        axes[2][k].imshow(occ[k], cmap="viridis", vmin=0, vmax=max(1e-6, float(occ.max())), interpolation="nearest")
        axes[2][k].set_title(f"{CLASSES[k]}: {100 * occ[k].mean():.1f} %", fontsize=7)
    fig.suptitle(title + "\nrow 2: red = bits of the pixel must be on, blue = off, gray = not used.   row 3: share of the class's "
                 "positive clauses that include the pixel (title: mean)", fontsize=7)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------- one run
def load_data(dev):
    d = D.load("cifar10", val=True)
    t = lambda k: torch.as_tensor(d[k]).to(dev)  # noqa: E731
    x = dict(xtr=t("x_train"), ytr=t("y_train"), xva=t("x_val"), yva=t("y_val"), xte=t("x_test"), yte=t("y_test"))
    n_sub = 3000 if TINY else int(os.environ.get("ISING_SUBSET", "0"))
    if n_sub:
        x["xtr"], x["ytr"] = x["xtr"][:n_sub], x["ytr"][:n_sub]
        if TINY:
            x["xva"], x["yva"], x["xte"], x["yte"] = x["xva"][:1000], x["yva"][:1000], x["xte"][:1000], x["yte"][:1000]
    x["raw"] = torch.as_tensor(D.cifar_raw_train()[:len(x["ytr"])]).to(dev)
    assert torch.equal(D.therm_flat(x["raw"][:256]), x["xtr"][:256]), "the thermometer on the device does not give the stored bits"
    x["raw_test"] = D._cifar_reference().load_raw()["x_test"][:N_MAPS]
    return x


class Trainer:
    """The model of a run and one training batch of it (shared by ``train`` and ``price``)."""

    def __init__(self, job, F, dev):
        torch.manual_seed(job["seed"])
        self.job, self.sp, self.path_a = job, job["spec"], job["path"] == "A"
        self.model = build(job, F, dev)
        self.opt = None if self.path_a else torch.optim.Adam(self.model.parameters(), lr=SET["B"]["lr"])
        self.cg = torch.Generator(device=dev).manual_seed(10_000 + job["seed"])          # the coupling's own random stream
        self.perm = I.pixel_permutation(GEOM, 0).to(dev)
        self.batch = SET[job["path"]]["batch"]

    def terms(self, epoch):
        return [dict(t, perm=self.perm if t["shuffled"] else None) for t in strengths(self.job, epoch)]

    def step(self, xb, yb, terms):
        m = self.model
        if self.path_a:
            votes = m.update(xb, yb)
            if any(t["rate"] for t in terms):
                gate = (m.evaluate_clauses(xb) > 0).any(dim=0) if self.sp.get("gated") else None
                I.step(m, terms, GEOM, generator=self.cg, clause_mask=gate)
            return votes, None
        votes = m(xb)
        loss = m.loss(votes, yb) + self.sp.get("lam", SET["B"]["lam"]) * m.expected_length()
        if any(t["rate"] for t in terms):
            loss = loss + I.energy_terms(terms, m._ste_mask(), GEOM, K, exact=bool(self.sp.get("exact")))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        if self.sp.get("clip_w"):
            m.w.data.clamp_(-1.0, 1.0)
        return votes.detach(), loss.detach()

    def frozen(self):
        """``(ordinary clauses as a library model in eval mode, include mask)``."""
        if self.path_a:
            return self.model.eval(), self.model.ta_state >= self.model.n_states
        return self.model.to_tsetlin(), self.model.w > 0

    def state(self):
        s = dict(model=self.model.state_dict(), cg=self.cg.get_state(), rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(self.cg.device) if self.cg.device.type == "cuda" else None)
        return dict(s, opt=self.opt.state_dict()) if self.opt else s

    def load(self, s):
        self.model.load_state_dict(s["model"])
        self.cg.set_state(s["cg"].cpu())
        torch.set_rng_state(s["rng"].cpu())
        if s.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(s["cuda_rng"].cpu(), self.cg.device)
        if self.opt:
            self.opt.load_state_dict(s["opt"])


def tracker(job, config):
    if TINY or os.environ.get("ISING_WANDB", "1") == "0":
        return None
    try:
        import wandb
        os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
        (J.PROG / ".cache").mkdir(exist_ok=True)
        wb = wandb.init(entity=os.environ.get("ISING_WANDB_ENTITY", "simulamet_mlc"), project="TM_ISING", id=f"ising-miss-{job['tag']}",
                        name=job["tag"], group=f"miss_{job['phase']}", job_type=job["phase"],
                        tags=[f"path{job['path']}", f"seed{job['seed']}"] + sorted({t["kind"] for t in job["spec"].get("terms", ())}),
                        config=config, resume="allow", dir=str(J.PROG / ".cache"), settings=wandb.Settings(init_timeout=180, console="off"))
        wb.define_metric("epoch")
        wb.define_metric("*", step_metric="epoch")
        return wb
    except Exception as e:                                           # tracking must never break training
        print(f"[wandb] off for this run: {type(e).__name__}: {e}", flush=True)
        return None


def train(job, dev, out, data=None):
    x = data or load_data(dev)
    xtr, ytr, raw = x["xtr"], x["ytr"], x["raw"]
    tr = Trainer(job, xtr.shape[1], dev)
    gen = torch.Generator().manual_seed(job["seed"])
    hp = dict(path=job["path"], seed=job["seed"], H=job["H"], spec=job["spec"], arm=arm_name(job["spec"]), clauses=CLAUSES, dataset="cifar10",
              encoding="therm3", aug=True, early=EARLY, n_train=len(ytr), **SET[job["path"]])
    rec = dict(tag=job["tag"], phase=job["phase"], hp=hp, env=R.environment(dev), status="running", curve=[], started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    ckpt = J.PROG / "models" / f"miss_{'tiny_' if TINY else ''}{job['tag']}.pt"
    maps, best_maps, first, elapsed = {}, None, 1, 0.0
    if ckpt.exists():                                                # continue an interrupted run
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        tr.load(ck["trainer"])
        gen.set_state(ck["gen"].cpu())
        rec["curve"], maps, best_maps, first, elapsed = ck["curve"], ck["maps"], ck["best_maps"], ck["epoch"] + 1, ck["elapsed"]
        rec["resumed_at"] = ck.get("resumed_at", []) + [ck["epoch"]]
        del ck
        print(f"[{job['tag']}] continuing after epoch {first - 1}", flush=True)
    wb = tracker(job, dict(hp, env=rec["env"]))
    xmap, ymap = x["xte"][:N_MAPS], x["yte"][:N_MAPS].cpu().numpy()
    n_tr, bs, stop, t_start = len(ytr), tr.batch, None, time.time()

    def checkpoint(epoch):
        ckpt.parent.mkdir(exist_ok=True)
        tmp = ckpt.with_suffix(f".tmp{os.getpid()}")
        torch.save(dict(trainer=tr.state(), gen=gen.get_state(), curve=rec["curve"], maps=maps, best_maps=best_maps, epoch=epoch,
                        elapsed=elapsed + time.time() - t_start, resumed_at=rec.get("resumed_at", [])), tmp)
        tmp.replace(ckpt)

    for epoch in range(first, EARLY["max_epochs"] + 1):
        tr.model.train()
        terms = tr.terms(epoch)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.time()
        order = torch.randperm(n_tr, generator=gen).to(dev)
        correct, loss_sum = torch.zeros((), device=dev), torch.zeros((), device=dev)
        for i in range(0, n_tr, bs):
            idx = order[i:i + bs]
            votes, loss = tr.step(D.therm_flat(D.augment(raw[idx])), ytr[idx], terms)
            correct += (votes.argmax(1) == ytr[idx]).sum()
            if loss is not None:
                loss_sum += loss * len(idx)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_s = time.time() - t0
        lib, mask = tr.frozen()
        va, te = evaluate(lib, x["xva"], x["yva"], sharing=True), evaluate(lib, x["xte"], x["yte"])
        length = mask.sum(dim=1)
        row = dict(epoch=epoch, strengths=[t["rate"] for t in terms], train_acc_running=100 * float(correct) / n_tr, val_acc=va.pop("acc"),
                   test_acc=te["acc"], train_s=train_s, **va, clauses_in_use=int((length > 0).sum()), literals_total=int(length.sum()),
                   max_clause_len=int(length.max()), top20_share=float(I.shared_literals(mask, K)[1].mean()),
                   **I.clause_stats(mask, GEOM, K), **I.order_parameter(mask),
                   **(I.state_ends(tr.model.ta_state, tr.model.n_states) if tr.path_a else I.saturation(tr.model.w)))
        if not tr.path_a:
            row["loss"] = float(loss_sum) / n_tr
            if not np.isfinite(row["loss"]):
                raise RuntimeError(f"the loss is not finite at epoch {epoch}")
        rec["curve"].append(row)
        best = max(rec["curve"], key=lambda r: r["val_acc"])         # the first epoch with the best validation accuracy
        row["best_val_acc"], row["epochs_since_improvement"] = best["val_acc"], epoch - best["epoch"]
        log, at_map = dict(row), epoch == 1 or epoch % MAP_EVERY == 0
        if at_map or best["epoch"] == epoch:
            m, p = activation_maps(lib, xmap)
            snap = (m, p, I.occupancy_maps(mask, GEOM, K).cpu().numpy())
            if at_map:
                maps[epoch] = snap
            if best["epoch"] == epoch:
                best_maps = (epoch,) + snap
            if wb is not None and at_map:
                try:
                    import wandb
                    fig = map_figure(x["raw_test"], m, p, ymap, snap[2], f"{job['tag']}, epoch {epoch}")
                    log["activation_maps"] = wandb.Image(fig)
                    _plt().close(fig)
                except Exception as e:
                    print(f"[wandb] image failed: {e}", flush=True)
        del mask, lib
        if wb is not None:
            try:
                wb.log(log)
            except Exception as e:
                print(f"[wandb] log failed: {e}", flush=True)
                wb = None
        print(f"[{job['tag']}] epoch {epoch:4d} train {row['train_acc_running']:6.2f} val {row['val_acc']:6.2f} (best {best['val_acc']:.2f} at "
              f"{best['epoch']}) test {row['test_acc']:6.2f} | strength {'+'.join(f'{s:g}' for s in row['strengths']) or '-'} len "
              f"{row['mean_clause_len']:.1f} included {100 * row['order_included']:.2f} % firing/example {row['firing_clauses_per_example']:.1f} "
              f"| {train_s:.1f}s", flush=True)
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
    np.savez_compressed(OUT / "maps" / f"{job['tag']}.npz", images=x["raw_test"], labels=ymap, epochs=np.array(ep),
                        maps=np.stack([maps[e][0] for e in ep]), preds=np.stack([maps[e][1] for e in ep]),
                        occupancy=np.stack([maps[e][2] for e in ep]), best_epoch=best_maps[0], best_map=best_maps[1], best_pred=best_maps[2],
                        best_occupancy=best_maps[3])
    _, mask = tr.frozen()
    ids, shares = I.shared_literals(mask, K)
    rec.update(status="done", finished=time.strftime("%Y-%m-%dT%H:%M:%S"), stop=stop, epochs_run=rec["curve"][-1]["epoch"],
               hours=(elapsed + time.time() - t_start) / 3600, train_s_per_epoch_mean=float(np.mean([r["train_s"] for r in rec["curve"]])),
               at_best={k: v for k, v in best.items() if k != "train_s"},
               shared_literals_last=dict(ids=ids.tolist(), shares=[[round(v, 4) for v in r] for r in shares.tolist()]))
    R.write(rec, out)
    ckpt.unlink(missing_ok=True)
    if wb is not None:
        try:
            wb.summary.update({f"best/{k}": v for k, v in rec["at_best"].items() if not isinstance(v, list)})
            wb.summary.update(dict(stop=rec["stop"], epochs_run=rec["epochs_run"], hours=rec["hours"]))
            wb.finish()
        except Exception as e:
            print(f"[wandb] finish failed: {e}", flush=True)


# ---------------------------------------------------------------------------- price
PRICE_ARMS = (("A", {}), ("A", dict(terms=[term("spatial", 1e-3)])), ("A", dict(terms=[term("diversity", 0.1)])),
              ("A", dict(terms=[term("spatial", 1e-3)], gated=True)),
              ("A", dict(terms=[term("spatial", 1e-3), term("diversity", 0.1), term("contradiction", 0.1)])),
              ("B", {}), ("B", dict(terms=[term("spatial", 1e-3)])), ("B", dict(terms=[term("diversity", 0.1)])),
              ("B", dict(terms=[term("spatial", 1e-3, norm="sym")], exact=True)),
              ("B", dict(terms=[term("spatial", 1e-3), term("diversity", 0.1), term("contradiction", 0.1)])))


def price(dev, n_batches=50):
    """Seconds per training epoch (from ``n_batches`` batches after 5 warm-up batches), seconds of the
    evaluation after an epoch, and peak memory, per arm. For planning; never reported as a result."""
    x = load_data(dev)
    rows = []
    for path, spec in PRICE_ARMS:
        job = mk("price", path, 0, spec, H=100)
        tr = Trainer(job, x["xtr"].shape[1], dev)
        tr.model.train()
        terms, bs = tr.terms(1), tr.batch
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        for b in range(n_batches + 5):
            if b == 5:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.time()
            idx = torch.arange(b * bs, (b + 1) * bs, device=dev) % len(x["ytr"])
            tr.step(D.therm_flat(D.augment(x["raw"][idx])), x["ytr"][idx], terms)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        per_batch = (time.time() - t0) / n_batches
        t0 = time.time()
        lib, mask = tr.frozen()
        evaluate(lib, x["xva"], x["yva"], sharing=True)
        evaluate(lib, x["xte"], x["yte"])
        I.clause_stats(mask, GEOM, K)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        rows.append(dict(tag=job["tag"], train_s_per_epoch=per_batch * math.ceil(len(x["ytr"]) / bs), eval_s=time.time() - t0,
                         peak_gib=torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else None))
        print(f"{job['tag']:60s} {rows[-1]['train_s_per_epoch']:7.1f} s/epoch  eval {rows[-1]['eval_s']:5.1f} s  "
              f"peak {rows[-1]['peak_gib'] or 0:5.1f} GiB", flush=True)
        del tr, lib, mask
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    env = R.environment(dev)
    R.write(dict(env=env, n_batches=n_batches, clauses=CLAUSES, n_train=len(x["ytr"]), rows=rows), OUT / f"price_{env['host'].split('.')[0]}.json")


# ---------------------------------------------------------------------------- report
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def paired(diffs):
    """Mean and 95 % interval (Student t) of per-seed differences."""
    d = np.asarray(diffs, dtype=float)
    if len(d) < 2:
        return dict(n=len(d), mean=float(d.mean()) if len(d) else float("nan"), lo=float("nan"), hi=float("nan"), all_positive=bool((d > 0).all()))
    half = T95[len(d) - 1] * d.std(ddof=1) / math.sqrt(len(d))
    return dict(n=len(d), mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half), all_positive=bool((d > 0).all()))


COLS = (("Arm", None), ("Validation", "val_acc"), ("Test at best validation", "test_acc"), ("Best epoch", "epoch"), ("Epochs run", None),
        ("Literals per clause", "mean_clause_len"), ("Included literals (%)", "order_included"), ("Clauses over half included (%)", "order_clauses_over_half"),
        ("Clauses that fire (%)", "frac_clauses_firing"), ("Uncovered examples (%)", "frac_uncovered"), ("Co-firing", "cofiring"),
        ("Overlap", "mean_jaccard"), ("Coherence (shuffled)", None), ("Contradictory clauses", "frac_contradictory_clauses"),
        ("Top-20 shared literals", "top20_share"), ("Train s/epoch", None))


def table(jobs_):
    L = ["| " + " | ".join(c for c, _ in COLS) + " |", "|" + "---|" * len(COLS)]
    for j in jobs_:
        r = rec_of(j["tag"])
        if r is None:
            continue
        b = r["at_best"]
        pct = ("order_included", "order_clauses_over_half", "frac_clauses_firing", "frac_uncovered")
        cells = []
        for name, key in COLS:
            if name == "Arm":
                cells.append(f"{j['path']} {arm_name(j['spec'])}" + (f", seed {j['seed']}" if j["seed"] != TUNE_SEED else ""))
            elif name == "Epochs run":
                cells.append(f"{r['epochs_run']} ({r['stop']})")
            elif name == "Coherence (shuffled)":
                cells.append(f"{b['coherence']:.3f} ({b['coherence_shuffled']:.3f})")
            elif name == "Train s/epoch":
                cells.append(f"{r['train_s_per_epoch_mean']:.1f}")
            elif key in pct:
                cells.append(f"{100 * b[key]:.2f}")
            elif key == "epoch":
                cells.append(str(b[key]))
            else:
                cells.append(f"{b[key]:.2f}" if key in ("val_acc", "test_acc") else f"{b[key]:.1f}" if key == "mean_clause_len" else f"{b[key]:.3f}")
        L.append("| " + " | ".join(cells) + " |")
    return L + [""] if len(L) > 2 else []


def lock_figure(path_):
    plt = _plt()
    fig, axes = plt.subplots(2, 2 * len(GRID), figsize=(4.2 * 2 * len(GRID), 6.2), squeeze=False)
    drawn = False
    for c, (path, kind) in enumerate((p, k) for p in ("A", "B") for k in GRID):
        base = rec_of(mk("lock", path, TUNE_SEED, {})["tag"])
        pts = [(j, rec_of(mk("lock", path, TUNE_SEED, dict(terms=[term(kind, j)]))["tag"])) for j in GRID[kind]]
        pts = [(j, r) for j, r in pts if r is not None]
        for row, (key, lab, scale) in enumerate((("val_acc", "validation accuracy (%)", 1), ("order_included", "included literals (%)", 100))):
            ax = axes[row][c]
            if pts:
                drawn = True
                ax.plot([j for j, _ in pts], [scale * (r["at_best"] if row == 0 else r["curve"][-1])[key] for _, r in pts], "o-", color="#d9483b", label="coupled")
            if base is not None:
                ax.axhline(scale * (base["at_best"] if row == 0 else base["curve"][-1])[key], color="#555555", ls="--", label="uncoupled")
            ax.set_xscale("log")
            ax.set_xlabel("coupling strength")
            ax.set_ylabel(lab)
            ax.set_title(f"Path {path}, {kind}", fontsize=9)
            ax.legend(fontsize=7)
    fig.suptitle("Lock-in map: accuracy at the best epoch and the share of included literals at the last epoch, against the coupling strength", fontsize=9)
    fig.tight_layout()
    if drawn:
        path_.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path_, dpi=130)
    plt.close(fig)
    return drawn


def maps_figure(tags, example, path_, what="maps"):
    """Rows: runs. Columns: up to 8 map epochs and the best epoch. ``what``: maps (one test image) or
    occupancy (one class)."""
    plt = _plt()
    data = {t: np.load(OUT / "maps" / f"{t}.npz") for t in tags if (OUT / "maps" / f"{t}.npz").exists()}
    if not data:
        return False
    epochs = sorted({int(e) for z in data.values() for e in z["epochs"]})
    if len(epochs) > 8:
        epochs = sorted({epochs[round(k * (len(epochs) - 1) / 7)] for k in range(8)})
    fig, axes = plt.subplots(len(data), len(epochs) + 2, figsize=(1.4 * (len(epochs) + 2), 1.7 * len(data) + 0.9), squeeze=False)
    for r, (t, z) in enumerate(data.items()):
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r][0].imshow(z["images"][example], interpolation="nearest") if what == "maps" else axes[r][0].axis("off")
        axes[r][0].set_ylabel(t, fontsize=6)
        axes[r][0].text(0.5, -0.12, t, fontsize=5, ha="center", va="top", transform=axes[r][0].transAxes)
        have = {int(e): k for k, e in enumerate(z["epochs"])}
        cols = [(e, have.get(e)) for e in epochs] + [(int(z["best_epoch"]), "best")]
        for c, (e, k) in enumerate(cols, 1):
            ax = axes[r][c]
            if k is None:
                ax.axis("off")                                       # this run had stopped before that epoch
                continue
            if what == "maps":
                mp = (z["best_map"] if k == "best" else z["maps"][k])[example]
                pred = (z["best_pred"] if k == "best" else z["preds"][k])[example]
                v = max(1.0, float(np.abs(mp).max()))
                ax.imshow(mp, cmap=_cmap(), vmin=-v, vmax=v, interpolation="nearest")
                ax.set_title(f"{'best ' if k == 'best' else ''}{e}: {CLASSES[int(pred)]}", fontsize=6)
            else:
                oc = (z["best_occupancy"] if k == "best" else z["occupancy"][k])[example]
                ax.imshow(oc, cmap="viridis", vmin=0, interpolation="nearest")
                ax.set_title(f"{'best ' if k == 'best' else ''}{e}: {100 * oc.mean():.1f} %", fontsize=6)
    fig.suptitle((f"Activation map of the prediction for test image {example} over training (red: bits must be on, blue: off). Title: epoch and prediction"
                  if what == "maps" else f"Occupancy of class {CLASSES[example]} over training: share of its positive clauses that include the pixel. "
                  "Title: epoch and mean"), fontsize=7)
    fig.tight_layout()
    path_.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_, dpi=130)
    plt.close(fig)
    return True


def report():
    figs = (OUT / "figures") if TINY else (J.PROG / "figures" / "missing")
    e = EARLY
    L = ["# Ising-inspired coupling on flat CIFAR-10: the missing checks", "",
         "Generated by `python code/missing.py report` from `results/missing/runs/*.json`. Plan (private repository): "
         "`torchtsetlin_plans/experiments/Ising_TM/PLAN_cifar10_missing.md`. W&B: project `TM_ISING`, groups `miss_<phase>`.", "",
         f"Flat CIFAR-10, 3-level colour thermometer, 45 000 / 5 000 / 10 000, {CLAUSES} clauses per class, augmentation (crop after padding 4, "
         f"flip). Path A: `TsetlinMachine` (T {SET['A']['T']}, s {SET['A']['s']:g}, literal budget {SET['A']['budget']}, batch {SET['A']['batch']}) "
         f"with a coupling step after every update. Path B: `DiffTM`, straight-through clause (lr {SET['B']['lr']:g}, sparsity penalty "
         f"{SET['B']['lam']:g}, batch {SET['B']['batch']}) with the coupling energy in the loss. Early stopping: any improvement of the validation "
         f"accuracy restarts the patience of {e['patience']} epochs (at least {e['min_epochs']}, at most {e['max_epochs']}). All numbers on ordinary "
         "clauses at the epoch with the best validation accuracy, one run per row. Strength: Path A, the probability per batch that an automaton "
         "with field 1 moves one state; Path B, the weight of the energy term. Uncovered: validation examples on which no positive clause of the "
         "true class fires. Co-firing: mean Jaccard overlap of the firing patterns of two positive clauses of a class on that class's examples. "
         "Overlap: the same on their literals. Top-20 shared literals: mean share of a class's positive clauses that include one of its 20 most "
         "shared literals.", ""]
    counts = []
    for ph in PHASES:
        js = JOBS[ph]()
        counts.append(f"{ph}: {sum(rec_of(j['tag']) is not None for j in js)} of {len(js)}")
    L += ["Runs done: " + "; ".join(counts) + ".", ""]
    lk, an, ct = choice("lock"), choice("anneal"), choice("ctrl")
    L += ["## C1. Lock-in map (constant strength, seed 0)", ""] + table(lock())
    if lock_figure(figs / "lock_in.png"):
        L += ["Figure: `figures/missing/lock_in.png`.", ""]
    if lk:
        L += ["| Path | Coupling | Lock-in strength | Working strength | Next strength | Validation at the working strength | Baseline | G1 |", "|---|---|---|---|---|---|---|---|"]
        for p in ("A", "B"):
            for kind, c in lk[p]["kinds"].items():
                L.append(f"| {p} | {kind} | {'none on the grid' if c['lock_in'] is None else format(c['lock_in'], 'g')} | {c['working']:g} | "
                         f"{'-' if c['next'] is None else format(c['next'], 'g')} | {c['working_val']:.2f} | {lk[p]['base_val']:.2f} | {'pass' if c['g1'] else 'fail'} |")
        L += ["", f"Horizon of the schedules (best epoch of the baseline): Path A {lk['A']['H']}, Path B {lk['B']['H']} epochs.", ""]
    if anneal():
        L += ["## C2. Annealing (seed 0)", "", "Schedules: `decayshort` linear to 0 at half the horizon, `decaylong` at the horizon, `delayed` off for "
              "the first quarter of the horizon.", ""] + table(anneal())
    if an:
        L += ["| Path | Coupling | Best strength | Best schedule | Validation | Best constant | G2 (schedule at least 1 pp better) |", "|---|---|---|---|---|---|---|"]
        L += [f"| {p} | {kind} | {c['rate']:g} | {c['schedule']} | {c['val']:.2f} | {c['best_constant_val']:.2f} | {'pass' if c['g2'] else 'fail'} |"
              for p in ("A", "B") for kind, c in an[p]["kinds"].items()] + [""]
    if ctrl():
        L += ["## C3. Mechanism (seed 0)", ""] + table(ctrl())
        m9 = [j for j in [mk("lock", "B", TUNE_SEED, {})] + ctrl() if j["path"] == "B" and (not j["spec"] or j["spec"].get("clip_w") or j["spec"].get("ste_backward"))]
        rows = [(j, rec_of(j["tag"])) for j in m9]
        if any(r for _, r in rows):
            L += ["Include weights outside the clipped identity (Path B), at the best epoch:", "", "| Arm | Validation | Weights above 1 (%) | Weights below −1 (%) |", "|---|---|---|---|"]
            L += [f"| {arm_name(j['spec'])} | {r['at_best']['val_acc']:.2f} | {100 * r['at_best']['frac_w_above_1']:.3f} | {100 * r['at_best']['frac_w_below_m1']:.3f} |"
                  for j, r in rows if r] + [""]
    if ct:
        L += ["| Path | Arm | Validation | Baseline | Literals per clause | Nearest generic regulariser (validation, literals) | G3 |", "|---|---|---|---|---|---|---|"]
        L += [f"| {p} | {arm_name(a['spec'])} | {a['val']:.2f} | {ct[p]['base_val']:.2f} | {a['clause_len']:.1f} | {arm_name(a['matched'])} "
              f"({a['matched_val']:.2f}, {a['matched_len']:.1f}) | {'pass' if a['g3'] else 'fail'} |" for p in ("A", "B") for a in ct[p]["all"]] + [""]
    if conf():
        L += ["## C4. Confirmation (seeds " + ", ".join(map(str, CONF_SEEDS)) + ")", "", "Paired difference of the test accuracy (at the best "
              "validation epoch) against the baseline of the same seed, in pp: mean, the 95 % interval (Student t) and the values per seed.", "",
              "| Path | Arm | Seeds | Test accuracy | Difference to the baseline | 95 % interval | Per seed | Difference to its matched regulariser |", "|---|---|---|---|---|---|---|---|"]
        for p in ("A", "B"):
            def test(spec, seed, p=p):
                r = rec_of(mk("conf", p, seed, spec, H=ct[p]["H"])["tag"])
                return None if r is None else r["at_best"]["test_acc"]

            def diffs(a, b):
                return [test(a, s) - test(b, s) for s in CONF_SEEDS if test(a, s) is not None and test(b, s) is not None]

            base = [test({}, s) for s in CONF_SEEDS if test({}, s) is not None]
            if base:
                L.append(f"| {p} | base | {len(base)} | {np.mean(base):.2f} | | | | |")
            for a in ct[p]["arms"]:
                for sp, role in ((a["spec"], ""), (a["matched"], " (matched regulariser)"), (a["shuffled"], " (shuffled control)")):
                    d = diffs(sp, {}) if sp is not None else []
                    if not d:
                        continue
                    s_, vals = paired(d), [test(sp, s) for s in CONF_SEEDS if test(sp, s) is not None]
                    dm = paired(diffs(sp, a["matched"])) if role == "" and diffs(sp, a["matched"]) else None
                    L.append(f"| {p} | {arm_name(sp)}{role} | {s_['n']} | {np.mean(vals):.2f} | {s_['mean']:+.2f} | {s_['lo']:+.2f} to {s_['hi']:+.2f} | "
                             + ", ".join(f"{v:+.2f}" for v in d) + f" | {'' if dm is None else format(dm['mean'], '+.2f')} |")
        L.append("")
    shown = []
    for p in ("A", "B"):
        tags = [mk("lock", p, TUNE_SEED, {})["tag"]]
        if an:
            tags += [mk("lock" if c["schedule"] == "constant" else "anneal", p, TUNE_SEED, dict(terms=[term(k, c["rate"], c["schedule"])]), H=an[p]["H"])["tag"]
                     for k, c in an[p]["kinds"].items()]
        elif lk:
            tags += [mk("lock", p, TUNE_SEED, dict(terms=[term(k, c["working"])]))["tag"] for k, c in lk[p]["kinds"].items()]
        tags += [mk("lock", p, TUNE_SEED, dict(terms=[term(k, GRID[k][-1])]))["tag"] for k in GRID]          # the strongest coupling: lock-in
        tags = list(dict.fromkeys(tags))
        for ex in range(2):
            if maps_figure(tags, ex, figs / f"maps_{p}_example{ex}.png"):
                shown.append(f"maps_{p}_example{ex}.png")
        for cls in (0, 3):
            if maps_figure(tags, cls, figs / f"occupancy_{p}_{CLASSES[cls]}.png", what="occupancy"):
                shown.append(f"occupancy_{p}_{CLASSES[cls]}.png")
    if shown:
        L += ["## Activation and occupancy maps over training", "", f"Per path: the baseline, the best arm of each coupling and the strongest coupling of "
              f"the grid; maps at epoch 1, every {MAP_EVERY} epochs and at the best epoch. Files in `figures/missing/`: " + ", ".join(f"`{f}`" for f in shown)
              + ". All maps of every run: `results/missing/maps/<tag>.npz` and W&B (`activation_maps`).", ""]
    prices = sorted(OUT.glob("price_*.json"))
    if prices:
        L += ["## Cost of one epoch (planning only, not a result)", "", "| Host, GPU | Arm | Train s/epoch | Evaluation s | Peak GiB |", "|---|---|---|---|---|"]
        for f in prices:
            pr = json.loads(f.read_text())
            L += [f"| {pr['env']['host'].split('.')[0]}, {pr['env']['gpu']} | {r['tag']} | {r['train_s_per_epoch']:.1f} | {r['eval_s']:.1f} | "
                  f"{r['peak_gib'] or 0:.1f} |" for r in pr["rows"]]
        L.append("")
    name = "REPORT_cifar_missing.md"
    target = (OUT / name) if TINY else (J.PROG / name)
    target.write_text("\n".join(L) + "\n")
    print(f"{target} written; " + "; ".join(counts) + f"; {len(shown)} map figures")


# ---------------------------------------------------------------------------- command line
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "list", "choose", "price", "report"])
    ap.add_argument("phase", nargs="?", choices=PHASES)
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.cmd == "report":
        return report()
    dev = torch.device(a.device)
    if a.cmd == "price":
        return price(dev)
    if a.phase is None:
        ap.error("this command needs a phase")
    if a.cmd == "choose":
        if a.phase not in CHOOSE:
            ap.error("conf is the last phase")
        ch = CHOOSE[a.phase]()
        OUT.mkdir(parents=True, exist_ok=True)
        R.write(ch, OUT / f"choice_{a.phase}.json")
        print(json.dumps({p: {k: v for k, v in c.items() if k != "all"} for p, c in ch.items()}, indent=1, default=float))
        return
    todo = [j for j in JOBS[a.phase]() if a.only in j["tag"]]
    if a.cmd == "list":
        print("\n".join(j["tag"] for j in todo) or f"no runs: phase {a.phase} needs `choose` of the phase before it")
        return
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    done = failed = 0
    data = None
    for job in todo:
        if R.STOP.exists():
            print("STOP file present: exiting", flush=True)
            break
        out, lock_ = OUT / "runs" / f"{job['tag']}.json", OUT / "runs" / f"{job['tag']}.lock"
        if rec_of(job["tag"]) is not None or not R.claim(lock_):
            continue
        print(f"== {job['tag']}", flush=True)
        try:
            data = data or load_data(dev)
            train(job, dev, out, data)
            done += 1
        except KeyboardInterrupt:
            print(f"[{job['tag']}] stopped; it continues from its last checkpoint next time", flush=True)
            break
        except Exception as e:
            failed += 1
            print(f"[{job['tag']}] FAILED: {type(e).__name__}: {e}", flush=True)
        finally:
            lock_.unlink(missing_ok=True)
    print(f"missing {a.phase}: {done} done, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
