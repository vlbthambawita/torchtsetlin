"""Long runs: the weight-update mechanism of the note (plans repo, experiments/diff_tm/
differentiable_tsetlin_machine_weight_update_mechanism.md) and the changes of its review, against the
Tsetlin machine and backprop clauses (ste), with early stopping and data augmentation.

Arms (the thresholded model of every arm is a library TsetlinMachine, which does the evaluation):
  tm          TsetlinMachine, Type I/II feedback
  ste         DiffTM straight-through, cross-entropy (experiments/diff_tm, its D1 setting)
  mech        the note as written: normalised MSE margin loss by Adam, gated Type Ia + Ib mean update, clamp
  mech_s      + the Type I part drawn at random: a clause is selected with probability gamma, a literal
                moves with probability (s-1)/s or 1/s
  mech_sn     + Type I also for the negative clauses of one other class drawn per example
  mech_snc    + one-sided clip in the loss (a class sum on the wrong side of the margin keeps its gradient)
  mech_full   + a Type I step that does not grow with s (alpha = w_max / 25)

Every run logs to W&B (project TM_DIFF, group nnu-<phase>; NNU_WANDB=0 switches it off): the metrics per epoch
and, at epoch 1, every 20 epochs and at the best epoch, the activation maps of 8 test images with the
per-class occupancy maps (also kept in results_long/maps/<tag>.npz).

Phases: smoke (tiny), price (2 epochs per arm at full size: seconds per epoch and memory), m (flat MNIST and
Fashion-MNIST), c (flat CIFAR-10), report.   python long.py <phase> [--device cuda:0] [--only <part of a tag>]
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
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "diff_tm" / "code"))
import data as D  # noqa: E402
from difftm import DiffTM  # noqa: E402

import torchtsetlin as tt  # noqa: E402
from torchtsetlin import interpret  # noqa: E402

RES, MODELS, STOP = HERE / "results_long", HERE / "models", HERE / "STOP"
TINY = os.environ.get("NNU_TINY", "0") == "1"
CKPT_EVERY = int(os.environ.get("NNU_CKPT", "25"))
MAP_EVERY, N_MAPS = (2 if TINY else 20), 8
GEOM = dict(mnist=(1, 28, 28), fmnist=(1, 28, 28), cifar10=(9, 32, 32))      # features are (channels, H, W), flattened
CLASSES = dict(mnist=[str(i) for i in range(10)],
               fmnist=["T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"],
               cifar10=["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"])

# ---------------------------------------------------------------------------- settings
MECH = dict(mech=dict(stochastic=False, neg=False, one_sided=False, alpha_fixed=False),
            mech_s=dict(stochastic=True, neg=False, one_sided=False, alpha_fixed=False),
            mech_sn=dict(stochastic=True, neg=True, one_sided=False, alpha_fixed=False),
            mech_snc=dict(stochastic=True, neg=True, one_sided=True, alpha_fixed=False),
            mech_full=dict(stochastic=True, neg=True, one_sided=True, alpha_fixed=True))
STE = dict(lr=0.01, t=0.5, lam=1e-4, batch=128)
# Per data set: clauses per class; the machine's (T, s) settings (each one is a baseline row); the mechanism's
# T = 0.2 x positive clauses per class (the note's rule) and its s; early stopping (no maximum number of epochs:
# a run ends by patience, or at the time cap as a safety net).
DATA = dict(
    mnist=dict(clauses=200, tm=[dict(T=10, s=10.0), dict(T=15, s=5.0)], tm_batch=50, tm_kw={}, mech=dict(T=20.0, s=5.0),
               early=dict(patience=50, min_epochs=50, max_epochs=None, time_cap_h=12.0), shift=2, flip=False),
    fmnist=dict(clauses=200, tm=[dict(T=10, s=10.0), dict(T=15, s=5.0)], tm_batch=50, tm_kw={}, mech=dict(T=20.0, s=5.0),
                early=dict(patience=50, min_epochs=50, max_epochs=None, time_cap_h=12.0), shift=2, flip=True),
    # the flat reference of experiments/cifar10_batch_clauses at 2 000 clauses per class (T 50, s 10, budget 32, batch 64)
    cifar10=dict(clauses=2000, tm=[dict(T=50, s=10.0)], tm_batch=64, tm_kw=dict(max_included_literals=32, boost_true_positive=True),
                 mech=dict(T=200.0, s=10.0), early=dict(patience=75, min_epochs=75, max_epochs=None, time_cap_h=72.0), shift=4, flip=True))
MECH_LR, MECH_BATCH, N_ERASE, W_MAX = 0.01, 128, 25.0, 1.0
SEEDS = dict(m=(0, 1, 2), c=(0,))
if TINY:
    for v in DATA.values():
        v.update(clauses=20, early=dict(patience=2, min_epochs=2, max_epochs=4, time_cap_h=1.0))
        v["mech"] = dict(v["mech"], T=2.0)


def jobs(phase):
    out = []
    sets = dict(m=("mnist", "fmnist"), c=("cifar10",), smoke=("mnist", "cifar10"), price=("mnist", "cifar10"))[phase]
    for ds in sets:
        cfg = DATA[ds]
        for seed in SEEDS.get(phase, (0,)):
            for aug in ((True,) if phase in ("smoke", "price") else (False, True)):
                base = dict(phase=phase, data=ds, seed=seed, aug=aug, clauses=cfg["clauses"])
                arms = [dict(base, arm="tm", **hp) for hp in (cfg["tm"][:1] if phase in ("smoke", "price") else cfg["tm"])]
                arms.append(dict(base, arm="ste", **STE))
                arms += [dict(base, arm=a, lr=MECH_LR, batch=MECH_BATCH, **cfg["mech"]) for a in MECH]
                for j in arms:
                    hp = f"_T{j['T']:g}s{j['s']:g}" if j["arm"] == "tm" else ""
                    j["tag"] = f"{phase}_{ds}_{j['arm']}{hp}{'_aug' if aug else ''}_s{seed}"
                    out.append(j)
    return out


# ---------------------------------------------------------------------------- data
def load(name, dev):
    d = D.load(name, val=name != "cifar10")
    if TINY:
        d = {k: (v[:2000] if "train" in k else v[:1000]) for k, v in d.items()}
    t = {k: torch.as_tensor(v).to(dev) for k, v in d.items()}
    if name == "cifar10":
        raw = D.cifar_raw_train()
        t["raw"] = torch.as_tensor(raw[:2000] if TINY else raw).to(dev)
        assert torch.equal(D.therm_flat(t["raw"][:256]), t["x_train"][:256]), "thermometer on the device differs from the stored bits"
        t["map_images"] = D._cifar_reference().load_raw()["x_test"][:N_MAPS]                 # uint8 (n, 32, 32, 3), on the host
    else:
        t["map_images"] = t["x_test"][:N_MAPS].view(N_MAPS, 28, 28).float().cpu().numpy()
    return t


def shift_flip(img, pad, flip):
    """Random shift (zero padding, random crop) and optional horizontal flip of Boolean images (B, H, W)."""
    B, H, W = img.shape
    dev = img.device
    xp = torch.zeros(B, H + 2 * pad, W + 2 * pad, dtype=img.dtype, device=dev)
    xp[:, pad:pad + H, pad:pad + W] = img
    i = torch.randint(0, 2 * pad + 1, (B, 1, 1), device=dev)
    j = torch.randint(0, 2 * pad + 1, (B, 1, 1), device=dev)
    rows = (i + torch.arange(H, device=dev).view(1, H, 1)).expand(B, H, W)
    cols = (j + torch.arange(W, device=dev).view(1, 1, W)).expand(B, H, W)
    out = xp[torch.arange(B, device=dev).view(B, 1, 1), rows, cols]
    if flip:
        out = torch.where((torch.rand(B, device=dev) < 0.5).view(B, 1, 1), out.flip(2), out)
    return out


def batch_of(d, name, idx, aug):
    if not aug:
        return d["x_train"][idx]
    cfg = DATA[name]
    if name == "cifar10":
        return D.therm_flat(D.augment(d["raw"][idx], pad=cfg["shift"], flip=cfg["flip"]))
    x = d["x_train"][idx]
    side = int(round(x.shape[1] ** 0.5))
    return shift_flip(x.view(-1, side, side), cfg["shift"], cfg["flip"]).reshape(len(idx), -1)


# ---------------------------------------------------------------------------- the mechanism
class Mech(nn.Module):
    """The note's model. Clause rows are laid out as the library lays them out (per class: the positive
    half, then the negative half; the note alternates, which changes nothing else)."""

    def __init__(self, n_features, n_classes, n_clauses, w_max=W_MAX):
        super().__init__()
        self.K, self.C, self.L, self.w_max = n_classes, n_clauses, 2 * n_features, w_max
        self.weights = nn.Parameter(torch.empty(n_classes * n_clauses, self.L).uniform_(-0.1, -0.01))
        within = torch.arange(n_classes * n_clauses) % n_clauses
        self.register_buffer("polarity", torch.where(within < (n_clauses + 1) // 2, 1.0, -1.0))
        self.register_buffer("cls", torch.arange(n_classes * n_clauses) // n_clauses)

    def forward(self, lit):
        soft = torch.sigmoid(self.weights)
        include = ((self.weights > 0).to(soft.dtype) - soft).detach() + soft
        clause = torch.clamp(1.0 - (1.0 - lit) @ include.t(), 0.0, 1.0)                     # (B, KC)
        return clause, (clause * self.polarity).view(-1, self.K, self.C).sum(dim=2)

    @torch.no_grad()
    def to_tsetlin(self, T):
        m = tt.TsetlinMachine(self.L // 2, self.K, self.C, T=T).to(self.weights.device)
        N = m.n_states
        m.ta_state.copy_(torch.where(self.weights > 0, N, N - 1).to(m.ta_state.dtype))
        m._refresh_include()
        return m.eval()


def type_i_delta(model, lit, clause, votes, y, T, s, stochastic, neg, generator=None):
    """The gated Type Ia + Ib update of the note as count matrices (the per-class loop of the note, summed by
    matrix products): per clause the mean over the examples that address it. `neg` adds the negative
    clauses of one other class per example, gated by (T + v) / 2T."""
    B, dev = lit.shape[0], lit.device
    K = model.K
    pos = model.polarity > 0
    vc = votes.clamp(-T, T)
    yc = y.view(B, 1)
    S = ((model.cls.view(1, -1) == yc) & pos.view(1, -1)).to(lit.dtype) * ((T - vc.gather(1, yc)) / (2 * T))
    n_addr = torch.bincount(y, minlength=K).to(lit.dtype)[model.cls] * pos
    if neg:
        yn = ((y + torch.randint(1, K, (B,), device=dev, generator=generator)) % K).view(B, 1)
        S = S + ((model.cls.view(1, -1) == yn) & ~pos.view(1, -1)).to(lit.dtype) * ((T + vc.gather(1, yn)) / (2 * T))
        n_addr = n_addr + torch.bincount(yn.view(-1), minlength=K).to(lit.dtype)[model.cls] * ~pos
    if stochastic:
        S = (torch.rand(S.shape, device=dev, generator=generator) < S).to(lit.dtype)
    A, Bm = S * clause, S * (1.0 - clause)
    n_true = A.t() @ lit                                                                    # (KC, L)
    n_false = A.sum(0).view(-1, 1) - n_true
    n_ib = Bm.sum(0).view(-1, 1)
    p_up, p_dn = (s - 1.0) / s, 1.0 / s
    if stochastic:
        up = torch.binomial(n_true.round(), torch.full_like(n_true, p_up), generator=generator)
        down = torch.binomial((n_false + n_ib).round(), torch.full_like(n_true, p_dn), generator=generator)
    else:
        up, down = p_up * n_true, p_dn * (n_false + n_ib)
    return (up - down) / n_addr.clamp(min=1.0).view(-1, 1)


def mech_step(model, opt, lit, y, T, s, stochastic, neg, one_sided, alpha_fixed):
    opt.zero_grad(set_to_none=True)
    clause, votes = model(lit)
    tgt = F.one_hot(y, model.K).bool()
    z = votes / T
    z = torch.where(tgt, z.clamp(max=1.0), z.clamp(min=-1.0)) if one_sided else z.clamp(-1.0, 1.0)
    loss = F.mse_loss(z, tgt.to(z.dtype) * 2.0 - 1.0)
    loss.backward()
    opt.step()
    alpha = model.w_max / N_ERASE if alpha_fixed else s * model.w_max / N_ERASE
    with torch.no_grad():
        model.weights.add_(type_i_delta(model, lit, clause.detach(), votes.detach(), y, T, s, stochastic, neg), alpha=alpha)
        model.weights.clamp_(-model.w_max, model.w_max)
    return loss.detach()


def selfcheck():
    """The matrix form against the note's per-class loop (deterministic arm), on random data."""
    torch.manual_seed(0)
    m = Mech(12, 3, 6)
    m.weights.data.uniform_(-0.5, 0.5)
    x = torch.rand(40, 12) < 0.5
    lit, y, T, s = torch.cat([x, ~x], 1).float(), torch.randint(0, 3, (40,)), 3.0, 5.0
    clause, votes = m(lit)
    got = type_i_delta(m, lit, clause.detach(), votes.detach(), y, T, s, False, False)
    want = torch.zeros_like(got)
    pos = (m.polarity > 0).view(3, 6)[0]
    gamma = ((T - votes.gather(1, y[:, None]).clamp(-T, T)) / (2 * T)).view(-1, 1, 1)
    for k in range(3):
        cm = y == k
        c_k = clause.detach().view(-1, 3, 6)[cm][:, k][:, pos].unsqueeze(-1)
        l_k = lit[cm].unsqueeze(1)
        dw = (gamma[cm] * (c_k * ((s - 1) / s * l_k - (1 - l_k) / s) - (1 - c_k) / s)).mean(dim=0)
        want.view(3, 6, -1)[k, pos] = dw.detach()
    assert torch.allclose(got, want, atol=1e-5), float((got - want).abs().max())
    lib = m.to_tsetlin(T)                                       # export: the library's sums = the model's, empty clauses aside
    inc = m.weights > 0
    assert torch.equal(lib.include.bool(), inc)
    g = torch.Generator().manual_seed(1)                        # the drawn update has the deterministic one as its mean
    mean = torch.stack([type_i_delta(m, lit, clause.detach(), votes.detach(), y, T, s, True, False, generator=g) for _ in range(4000)]).mean(0)
    assert float((mean - want).abs().max()) < 0.05, float((mean - want).abs().max())
    img = torch.rand(8, 28, 28) < 0.3
    assert torch.equal(shift_flip(img, 0, False), img) and shift_flip(img, 2, True).shape == img.shape
    print("selfcheck: ok")


# ---------------------------------------------------------------------------- one run
def environment(dev):
    try:
        sha = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        sha = "unknown"
    return dict(host=platform.node(), python=sys.version.split()[0], torch=torch.__version__, torchtsetlin=tt.__version__,
                gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", git_sha=sha)


def write(rec, path):
    tmp = Path(path).with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec, indent=1, default=float) + "\n")
    tmp.replace(path)


def tracker(job, config):
    if os.environ.get("NNU_WANDB", "1") == "0" or job["phase"] in ("smoke", "price"):
        return None
    try:
        import wandb
        os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
        (HERE / ".cache").mkdir(exist_ok=True)
        run = wandb.init(entity=os.environ.get("NNU_WANDB_ENTITY", "simulamet_mlc"), project=os.environ.get("NNU_WANDB_PROJECT", "TM_DIFF"),
                         id=f"nnu-{job['tag']}", name=job["tag"], group=f"nnu-{job['phase']}", job_type=job["arm"],
                         tags=[job["arm"], job["data"], f"c{job['clauses']}", "aug" if job["aug"] else "noaug"], config=config,
                         resume="allow", dir=str(HERE / ".cache"), settings=wandb.Settings(init_timeout=180, console="off"))
        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")
        return run
    except Exception as e:                                      # tracking must never break training
        print(f"[wandb] off for this run: {type(e).__name__}: {e}", flush=True)
        return None


@torch.no_grad()
def evaluate(lib, d, with_overlap):
    acc = lambda x, y: 100 * sum(int((lib.predict(x[i:i + 2000]) == y[i:i + 2000]).sum()) for i in range(0, len(y), 2000)) / len(y)  # noqa: E731
    C = lib.n_clauses
    inc = lib.include.bool().view(lib.n_classes, C, -1)
    half = (C + 1) // 2
    length = inc.sum(-1).float()
    row = dict(val_acc=acc(d["x_val"], d["y_val"]), test_acc=acc(d["x_test"], d["y_test"]),
               train_acc=acc(d["x_train"][:10000], d["y_train"][:10000]), mean_clause_len=float(length.mean()),
               len_pos=float(length[:, :half].mean()), len_neg=float(length[:, half:].mean()), frac_empty=float((length == 0).float().mean()))
    if with_overlap:                                            # mean Jaccard overlap of the positive clauses of a class
        tot, n = 0.0, 0
        for k in range(lib.n_classes):
            p = inc[k, :half].float()
            inter = p @ p.t()
            cnt = p.sum(-1)
            jac = inter / (cnt[:, None] + cnt[None, :] - inter).clamp(min=1)
            tot += float(jac.sum() - jac.diagonal().sum())
            n += half * (half - 1)
        row["overlap_pos"] = tot / max(n, 1)
    return row


# ---------------------------------------------------------------------------- activation and occupancy maps
@torch.no_grad()
def activation_maps(lib, x, geom):
    """(n, H, W): firing positive clauses of the predicted class that need a bit of the pixel on, minus off."""
    imp = interpret.local_feature_importance(lib, x, normalize=False)
    f = imp.shape[1] // 2
    return (imp[:, :f] - imp[:, f:]).reshape(-1, *geom).sum(1).cpu().numpy(), lib.predict(x).cpu().numpy()


@torch.no_grad()
def occupancy_maps(lib, geom):
    """(K, H, W): per class, the share of its positive clauses that include a literal of the pixel."""
    ch, H, W = geom
    C = lib.n_clauses
    pos = lib.include.bool().view(lib.n_classes, C, 2 * ch, H * W)[:, :(C + 1) // 2]
    return pos.any(dim=2).float().mean(dim=1).reshape(lib.n_classes, H, W).cpu().numpy()


def map_figure(images, maps, preds, labels, occ, names, title):
    """Row 1: the test images. Row 2: the activation map of each prediction. Row 3: occupancy per class."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("evidence", ["#257de0", "#efefef", "#d9483b"])
    n = max(len(images), len(occ))
    fig, axes = plt.subplots(3, n, figsize=(1.5 * n, 5.3), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k in range(len(images)):
        axes[0][k].imshow(images[k], cmap="gray" if images[k].ndim == 2 else None, interpolation="nearest")
        axes[0][k].set_title(f"true: {names[labels[k]]}", fontsize=7)
        v = max(1.0, float(np.abs(maps[k]).max()))
        axes[1][k].imshow(maps[k], cmap=cmap, vmin=-v, vmax=v, interpolation="nearest")
        axes[1][k].set_title(f"{names[preds[k]]} ({'correct' if preds[k] == labels[k] else 'wrong'})", fontsize=7)
    for k in range(len(occ)):
        axes[2][k].imshow(occ[k], cmap="viridis", vmin=0, vmax=max(1e-6, float(occ.max())), interpolation="nearest")
        axes[2][k].set_title(f"{names[k]}: {100 * occ[k].mean():.1f} %", fontsize=7)
    fig.suptitle(title + "\nrow 2: red = bits of the pixel must be on, blue = off, gray = not used.   row 3: share of the class's "
                 "positive clauses that include the pixel (title: mean)", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig, plt


def train(job, dev, out):
    name, arm, cfg = job["data"], job["arm"], DATA[job["data"]]
    d = load(name, dev)
    n, F_in, K = len(d["y_train"]), d["x_train"].shape[1], 10
    early = cfg["early"] if job["phase"] in ("m", "c", "smoke") else dict(patience=10 ** 9, min_epochs=0, max_epochs=2, time_cap_h=10 ** 9)
    torch.manual_seed(job["seed"])
    opt = None
    if arm == "tm":
        model = tt.TsetlinMachine(F_in, K, job["clauses"], T=job["T"], s=job["s"], **cfg["tm_kw"]).to(dev)
        bs, export = cfg["tm_batch"], lambda: model

        def fit(xb, yb):
            model.update(xb, yb)
    elif arm == "ste":
        model = DiffTM(F_in, K, job["clauses"], clause="ste", temperature=STE["t"], seed=job["seed"]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=STE["lr"])
        bs, export = STE["batch"], lambda: model.to_tsetlin()

        def fit(xb, yb):
            loss = F.cross_entropy(model(xb), yb) + STE["lam"] * model.expected_length()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    else:
        model = Mech(F_in, K, job["clauses"]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=job["lr"])
        bs, export = job["batch"], lambda: model.to_tsetlin(job["T"])

        def fit(xb, yb):
            x = xb.to(torch.float32)
            mech_step(model, opt, torch.cat([x, 1.0 - x], 1), yb, job["T"], job["s"], **MECH[arm])
    hp = dict({k: v for k, v in job.items() if k not in ("tag", "phase")}, n_train=n, n_features=F_in, batch_size=bs, early=early,
              **(dict(mech_flags=MECH[arm], n_erase=N_ERASE, w_max=W_MAX) if arm in MECH else {}), tiny=TINY)
    rec = dict(tag=job["tag"], phase=job["phase"], arm=arm, data=name, seed=job["seed"], aug=job["aug"], hp=hp, env=environment(dev),
               status="running", curve=[], started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    gen = torch.Generator().manual_seed(job["seed"])
    ckpt = MODELS / f"{job['tag']}.pt"
    first, elapsed = 1, 0.0
    maps, best_maps = {}, None                                   # epoch -> (activation, predictions, occupancy)
    xmap, ymap, geom, names = d["x_test"][:N_MAPS], d["y_test"][:N_MAPS].cpu().numpy(), GEOM[name], CLASSES[name]
    if job["phase"] in ("m", "c") and ckpt.exists():            # an interrupted run continues from its last checkpoint
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        if opt is not None:
            opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"].cpu())
        torch.set_rng_state(ck["rng"].cpu())
        if dev.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), dev)
        rec["curve"], first, elapsed = ck["curve"], ck["epoch"] + 1, ck["elapsed"]
        maps, best_maps = ck.get("maps", {}), ck.get("best_maps")
        rec["resumed_at"] = ck.get("resumed_at", []) + [ck["epoch"]]
        print(f"[{job['tag']}] continuing after epoch {ck['epoch']}", flush=True)
        del ck
    wb = tracker(job, dict(hp, env=rec["env"]))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t_start, stop = time.time(), None
    max_epochs = early["max_epochs"] or 10 ** 9
    for epoch in range(first, max_epochs + 1):
        model.train()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.time()
        perm = torch.randperm(n, generator=gen).to(dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            fit(batch_of(d, name, idx, job["aug"]), d["y_train"][idx])
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_s = time.time() - t0
        best_before = max((r["val_acc"] for r in rec["curve"]), default=-1.0)
        lib = export()
        row = dict(epoch=epoch, train_s=train_s, **evaluate(lib, d, with_overlap=False))
        is_best, at_map = row["val_acc"] > best_before, epoch == 1 or epoch % MAP_EVERY == 0
        if is_best:
            row.update(evaluate(lib, d, with_overlap=True))
        log = dict(row, best_val_acc=max(best_before, row["val_acc"]))
        if is_best or at_map:
            m, p = activation_maps(lib, xmap, geom)
            snap = (m, p, occupancy_maps(lib, geom))
            if at_map:
                maps[epoch] = snap
            if is_best:
                best_maps = (epoch,) + snap
            if at_map and (wb is not None or job["phase"] == "smoke"):
                try:
                    fig, plt = map_figure(d["map_images"], m, p, ymap, snap[2], names, f"{job['tag']}, epoch {epoch}")
                    if wb is not None:
                        import wandb
                        log["activation_maps"] = wandb.Image(fig)
                    else:
                        fig.savefig(out.with_name(f"{job['tag']}_maps_e{epoch}.png"), dpi=110)
                    plt.close(fig)
                except Exception as e:
                    print(f"[maps] figure failed: {type(e).__name__}: {e}", flush=True)
        del lib
        model.train()
        rec["curve"].append(row)
        if wb is not None:
            try:
                wb.log(log)
            except Exception as e:
                print(f"[wandb] log failed: {e}", flush=True)
                wb = None
        print(f"[{job['tag']}] epoch {epoch:4d} val {row['val_acc']:6.2f} test {row['test_acc']:6.2f} train {row['train_acc']:6.2f} | "
              f"len {row['len_pos']:.1f}/{row['len_neg']:.1f} | {train_s:.1f}s", flush=True)
        top = max(rec["curve"], key=lambda r: (r["val_acc"], -r["epoch"]))
        hours = (elapsed + time.time() - t_start) / 3600
        if epoch >= early["min_epochs"] and epoch - top["epoch"] >= early["patience"]:
            stop = "patience"
        elif hours >= early["time_cap_h"]:
            stop = "time cap"
        elif epoch == max_epochs:
            stop = "max epochs"
        if stop:
            break
        if job["phase"] in ("m", "c") and (epoch % CKPT_EVERY == 0 or STOP.exists()):
            MODELS.mkdir(exist_ok=True)
            tmp = ckpt.with_suffix(f".tmp{os.getpid()}")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict() if opt is not None else None, gen=gen.get_state(),
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                            curve=rec["curve"], epoch=epoch, elapsed=elapsed + time.time() - t_start, maps=maps, best_maps=best_maps,
                            resumed_at=rec.get("resumed_at", [])), tmp)
            tmp.replace(ckpt)
        if STOP.exists():
            raise KeyboardInterrupt
    top = max(rec["curve"], key=lambda r: (r["val_acc"], -r["epoch"]))
    rec.update(status="done", stop=stop, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), epochs_run=rec["curve"][-1]["epoch"],
               hours=(elapsed + time.time() - t_start) / 3600, best_epoch=top["epoch"],
               at_best={k: v for k, v in top.items() if k not in ("epoch", "train_s")},
               train_s_per_epoch=float(np.mean([r["train_s"] for r in rec["curve"]])),
               peak_gib=torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else None)
    if maps and job["phase"] != "price":
        ep = sorted(maps)
        mdir = out.parent / "maps" if job["phase"] == "smoke" else RES / "maps"
        mdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(mdir / f"{job['tag']}.npz", images=d["map_images"], labels=ymap, epochs=np.array(ep),
                            maps=np.stack([maps[e][0] for e in ep]), preds=np.stack([maps[e][1] for e in ep]),
                            occupancy=np.stack([maps[e][2] for e in ep]), best_epoch=best_maps[0], best_map=best_maps[1],
                            best_pred=best_maps[2], best_occupancy=best_maps[3])
        rec["maps_file"] = str((mdir / f"{job['tag']}.npz").relative_to(HERE))
    write(rec, out)
    ckpt.unlink(missing_ok=True)
    if wb is not None:
        try:
            wb.summary.update({f"best/{k}": v for k, v in rec["at_best"].items()})
            wb.summary.update(dict(best_epoch=rec["best_epoch"], epochs_run=rec["epochs_run"], stop=stop, hours=rec["hours"]))
            wb.finish()
        except Exception as e:
            print(f"[wandb] finish failed: {e}", flush=True)


# ---------------------------------------------------------------------------- report
def report():
    ms = lambda v: f"{np.mean(v):.2f} ± {np.std(v):.2f} ({len(v)})"  # noqa: E731
    out = ["# Long runs (generated by `python long.py report`)", ""]
    price = [json.loads(p.read_text()) for p in sorted((RES / "price").glob("*.json"))]
    if price:
        out += ["## Price: 2 epochs per arm at full size", "", "| Data | Arm | GPU | Seconds per epoch | Peak memory (GiB) | Hours per 100 epochs (training only) |", "|---|---|---|---|---|---|"]
        for r in price:
            out.append(f"| {r['data']} | {r['arm']} | {r['env']['gpu']} | {r['train_s_per_epoch']:.1f} | {r['peak_gib']:.1f} | {r['train_s_per_epoch'] * 100 / 3600:.2f} |")
        out.append("")
    recs = [json.loads(p.read_text()) for p in sorted((RES / "runs").glob("*.json"))]
    recs = [r for r in recs if r.get("status") == "done"]
    for ds in DATA:
        rs = [r for r in recs if r["data"] == ds]
        if not rs:
            continue
        out += [f"## {ds}: {DATA[ds]['clauses']} clauses per class, accuracy in % at the best validation epoch, mean ± std (seeds)", "",
                "| Arm | Setting | Augmentation | Test | Validation | Train (10 000) | Literals per clause, positive / negative | Overlap of positive clauses | Best epoch | Epochs run |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        groups = {}
        for r in rs:
            hp = r["hp"]
            setting = f"T={hp['T']:g}, s={hp['s']:g}" if "T" in hp else ""
            groups.setdefault((r["arm"], setting, r["aug"]), []).append(r)
        order = ["tm", "ste"] + list(MECH)
        for (arm, setting, aug), g in sorted(groups.items(), key=lambda kv: (kv[0][2], order.index(kv[0][0]), kv[0][1])):
            b = lambda k: [r["at_best"][k] for r in g if k in r["at_best"]]  # noqa: E731
            out.append(f"| {arm} | {setting} | {'yes' if aug else 'no'} | {ms(b('test_acc'))} | {ms(b('val_acc'))} | {ms(b('train_acc'))} | "
                       f"{np.mean(b('len_pos')):.1f} / {np.mean(b('len_neg')):.1f} | {np.mean(b('overlap_pos')):.3f} | "
                       f"{ms([r['best_epoch'] for r in g])} | {ms([r['epochs_run'] for r in g])} |")
        out.append("")
    (HERE / "REPORT_long.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


# ---------------------------------------------------------------------------- runner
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
    ap.add_argument("phase", choices=["smoke", "price", "m", "c", "report", "selfcheck", "list"])
    ap.add_argument("--only", default="", help="part of a run tag")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.phase == "report":
        return report()
    if a.phase == "selfcheck":
        return selfcheck()
    todo = [j for j in jobs(a.phase) if a.only in j["tag"]]
    if a.phase == "list":
        return print("\n".join(j["tag"] for j in todo))
    dev = torch.device(a.device)
    out_dir = RES / (a.phase if a.phase in ("smoke", "price") else "runs")
    out_dir.mkdir(parents=True, exist_ok=True)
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
            print(f"[{job['tag']}] stopped; it continues from its last checkpoint next time", flush=True)
            break
        except Exception as e:
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"[{job['tag']}] FAILED: {type(e).__name__}: {e}", flush=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        finally:
            lock.unlink(missing_ok=True)
    print(f"{a.phase}: {done} done, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
