"""One-seed check of the note `differentiable_tsetlin_machine_weight_update_mechanism.md` (plans repo,
experiments/diff_tm): its model and training step as written, at the defaults of its tuning workflow.

  as_written   the note's code (normalised MSE margin loss by Adam, then the gated Type Ia + Ib mean update, clamp)
  stochastic   the same, but the Type I part is drawn as the automata draw it: each clause selected with
               probability gamma per example, each literal moved with probability (s-1)/s or 1/s

The thresholded model is evaluated by the library. python mechanism.py [--gpu 0]
"""
import argparse
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import hybrid as H
import quick as Q
from quick import tt

RES = Q.HERE / "results_mechanism"


class DTM(nn.Module):                                   # the note's model, unchanged
    def __init__(self, num_features, num_classes, clauses_per_class=200, w_max=1.0):
        super().__init__()
        self.num_literals, self.num_classes, self.clauses_per_class, self.w_max = 2 * num_features, num_classes, clauses_per_class, w_max
        self.weights = nn.Parameter(torch.empty(num_classes, clauses_per_class, self.num_literals).uniform_(-0.1, -0.01))
        pol = torch.ones(num_classes, clauses_per_class)
        pol[:, 1::2] = -1.0
        self.register_buffer("polarities", pol)

    def forward(self, literals):
        soft = torch.sigmoid(self.weights)
        include = ((self.weights > 0.0).float() - soft).detach() + soft
        violations = torch.einsum("bf,kcf->bkc", 1.0 - literals, include)
        clause_out = torch.clamp(1.0 - violations, min=0.0, max=1.0)
        return clause_out, (clause_out * self.polarities.unsqueeze(0)).sum(dim=-1)

    @torch.no_grad()
    def to_tsetlin(self, T):
        K, C, L = self.weights.shape
        order = torch.cat([torch.arange(0, C, 2), torch.arange(1, C, 2)])         # the library: positive half first
        m = tt.TsetlinMachine(L // 2, K, C, T=T).to(self.weights.device)
        N = m.n_states
        m.ta_state.copy_(torch.where(self.weights[:, order].reshape(K * C, L) > 0, N, N - 1).to(m.ta_state.dtype))
        m._refresh_include()
        return m.eval()


def step(model, opt, literals, y, T, s, n_erase, stochastic):
    opt.zero_grad()
    clause_out, votes = model(literals)
    targets = F.one_hot(y, model.num_classes).float() * 2.0 - 1.0
    loss = F.mse_loss(torch.clamp(votes / T, -1.0, 1.0), targets)
    loss.backward()
    opt.step()
    alpha, pos, neg = s * model.w_max / n_erase, (s - 1.0) / s, 1.0 / s
    with torch.no_grad():
        B = literals.size(0)
        pos_mask = model.polarities[0] > 0
        v_y = votes.gather(1, y.unsqueeze(1)).squeeze(1)
        gamma = ((T - torch.clamp(v_y, -T, T)) / (2.0 * T)).view(B, 1, 1)
        for k in range(model.num_classes):
            cm = y == k
            if not cm.any():
                continue
            c_k = clause_out[cm][:, k][:, pos_mask].unsqueeze(-1)
            g_k, l_k = gamma[cm], literals[cm].unsqueeze(1)
            if stochastic:
                sel = (torch.rand(c_k.shape, device=c_k.device) < g_k).float()                 # (B_k, C_pos, 1)
                r = torch.rand(c_k.shape[0], c_k.shape[1], literals.shape[1], device=c_k.device)
                ia = c_k * ((r < pos).float() * l_k - (r < neg).float() * (1.0 - l_k))
                ib = (1.0 - c_k) * (r < neg).float()
                dw = (sel * (ia - ib)).mean(dim=0)
            else:
                dw = (g_k * (c_k * (pos * l_k - neg * (1.0 - l_k)) - (1.0 - c_k) * neg)).mean(dim=0)
            model.weights.data[k, pos_mask] += alpha * dw
        model.weights.data.clamp_(-model.w_max, model.w_max)
    return loss.item()


@torch.no_grad()
def diagnostics(model, d, T):
    lit = torch.cat([d["x_train"][:5000].float(), 1 - d["x_train"][:5000].float()], 1)
    y = d["y_train"][:5000]
    clause_out, votes = model(lit)
    inc = model.weights > 0
    pos = model.polarities[0] > 0
    length = inc.sum(-1).float()
    p = inc[:, pos].float()                                                    # (K, C_pos, L)
    inter = torch.einsum("kcl,kdl->kcd", p, p)
    n = p.sum(-1)
    union = (n[:, :, None] + n[:, None, :] - inter).clamp(min=1)
    off = ~torch.eye(p.shape[1], dtype=torch.bool, device=p.device)
    fire = torch.stack([clause_out[y == k][:, k][:, pos].mean() for k in range(model.num_classes)]).mean()
    return dict(len_pos=float(length[:, pos].mean()), len_neg=float(length[:, ~pos].mean()),
                jaccard_pos_same_class=float((inter / union)[:, off].mean()), pos_firing_rate=float(fire),
                empty_pos=float((length[:, pos] == 0).float().mean()), empty_neg=float((length[:, ~pos] == 0).float().mean()),
                margin_saturated=float((votes.gather(1, y[:, None]) >= T).float().mean()),
                votes_mean_target=float(votes.gather(1, y[:, None]).mean()), votes_mean_all=float(votes.mean()))


def run(tag, data, subset, lr, stochastic, dev, T=20.0, s=5.0, n_erase=25.0, seed=0, batch=128):
    path = RES / f"{tag}.json"
    if path.exists():
        return
    d = H.tensors(data, subset, dev)
    n, epochs = len(d["y_train"]), H.epochs_for(len(d["y_train"]))
    torch.manual_seed(seed)
    model = DTM(d["x_train"].shape[1], 10, 200).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rec = dict(tag=tag, arm="stochastic" if stochastic else "as_written", data=data, n_train=n, seed=seed, lr=lr, T=T, s=s,
               n_erase=n_erase, batch=batch, epochs=epochs, curve=[])
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, batch):
            x = d["x_train"][perm[i:i + batch]].float()
            step(model, opt, torch.cat([x, 1 - x], 1), d["y_train"][perm[i:i + batch]], T, s, n_erase, stochastic)
        row = Q.tm_row(model.to_tsetlin(T), d, epoch)
        if epoch in (1, 2, 5, 10, 20, epochs) or epoch % 20 == 0:
            row.update(diagnostics(model, d, T))
        rec["curve"].append(row)
    rec["diagnostics_last"] = diagnostics(model, d, T)
    rec["seconds"] = time.time() - t0
    Q.finish(rec, path)
    print("   ", {k: round(v, 3) for k, v in rec["diagnostics_last"].items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.gpu}")
    i, n = map(int, a.shard.split("/"))
    jobs = [(ds, sub, lr, st) for ds, sub in (("mnist", 5000), ("mnist", 0)) for st in (False, True) for lr in (1e-2, 1e-3)]
    for ds, sub, lr, st in jobs[i::n]:
        run(f"{H.key(ds, sub)}_{'stoch' if st else 'written'}_lr{lr:g}", ds, sub, lr, st, dev)
