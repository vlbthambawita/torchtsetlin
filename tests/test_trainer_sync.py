"""The Trainer keeps its running sums on the device and reads them back once per epoch (issue #31)."""
import math
import warnings

import pytest
import torch

import torchtsetlin as tt
from torchtsetlin import metrics as M
from torchtsetlin.data import make_segmentation_shapes

BATCH = 16


def _host_loop(model, x, y, task, seed):
    """The epoch `Trainer.fit` runs, with every number read back per batch (the old way)."""
    torch.manual_seed(seed)
    model.train()
    idx = torch.randperm(x.shape[0], device=x.device)
    total, good, err = 0, 0.0, 0.0
    for i in range(0, x.shape[0], BATCH):
        j = idx[i:i + BATCH]
        votes = model.update(x[j], y[j])
        total += votes.shape[0]
        if task == "classification":
            good += float((votes.argmax(1) == y[j]).sum())
        elif task == "multilabel":
            good += float(((votes > 0) == y[j].bool()).float().mean(1).sum())
        elif task == "regression":
            err += float((model.votes_to_targets(votes) - y[j]).abs().sum())
        else:  # segmentation with ignore_index
            flat = model._coerce_targets(y[j], len(j), x.device).reshape(-1)
            keep = flat != model.ignore_index
            total -= int((~keep).sum())
            good += float((votes.argmax(1)[keep] == flat[keep]).sum())
    return (err if task == "regression" else good) / total


def _case(task, device):
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(200, 8, generator=g) < 0.5).to(device)
    if task == "classification":
        return lambda: tt.TsetlinMachine(8, 3, 20, T=10, s=4.0), x, torch.randint(0, 3, (200,), generator=g).to(device)
    if task == "multilabel":
        return lambda: tt.CoalescedTsetlinMachine(8, 3, 30, T=10, multi_label=True), x, x[:, :3].clone()
    if task == "regression":
        return lambda: tt.RegressionTsetlinMachine(8, 30, T=20, y_range=(0, 3)), x, x[:, :3].float().sum(1)
    xs, ys = make_segmentation_shapes(48, size=12, seed=0, device=device)
    ys = ys.clone()
    ys[:, :2] = 255                                    # two rows of every mask are ignored
    return (lambda: tt.SegmentationTsetlinMachine(3, n_clauses=20, T=15, s=5.0, patch_size=3, ignore_index=255),
            xs, ys)


@pytest.mark.parametrize("task", ["classification", "multilabel", "regression", "segmentation"])
def test_running_metric_equals_the_per_batch_readback(device, task):
    make, x, y = _case(task, device)
    torch.manual_seed(1)
    a = make().to(device)
    torch.manual_seed(1)
    b = make().to(device)
    trainer = tt.Trainer(a, batch_size=BATCH, verbose=False)
    assert trainer.task == task
    expected = [_host_loop(b, x, y, task, seed) for seed in (5, 6)]
    got = []
    for seed in (5, 6):
        torch.manual_seed(seed)
        logs = trainer.fit((x, y), epochs=1).epochs[-1]
        got.append(logs["batch_mae" if task == "regression" else "batch_accuracy"])
    assert torch.equal(a.ta_state, b.ta_state), "the two loops did not train the same model"
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert 0 < got[-1] and (task == "regression" or got[-1] <= 1)


def _syncs_in_one_epoch(trainer, data):
    prev = torch.cuda.get_sync_debug_mode()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            trainer.fit(data, epochs=1)
        finally:
            torch.cuda.set_sync_debug_mode(prev)
    return sum("called a synchronizing CUDA operation" in str(w.message) for w in caught)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("task", ["classification", "multilabel", "regression", "segmentation"])
def test_fit_does_not_synchronise_once_per_batch(task):
    make, x, y = _case(task, torch.device("cuda"))
    n = 3 * BATCH                                      # every batch has the same shape
    reps = (1,) * (x.dim() - 1)
    small = (x[:n], y[:n])
    large = (x[:n].repeat(8, *reps), y[:n].repeat(8, *([1] * (y.dim() - 1))))
    trainer = tt.Trainer(make().to("cuda"), batch_size=BATCH, verbose=False)
    for _ in range(4):                                 # allocate, compile and capture the update first
        trainer.fit(small, epochs=1)
    few, many = _syncs_in_one_epoch(trainer, small), _syncs_in_one_epoch(trainer, large)
    # The segmentation model validates its label map on the host once per update (it raises a
    # ValueError for a bad label); that one readback is the model's, not the trainer's.
    own = 21 if task == "segmentation" else 0
    assert many - few == own, f"{few} synchronisations in 3 batches, {many} in 24: the trainer adds some per batch"


def test_metric_helpers_return_the_same_numbers(device):
    g = torch.Generator().manual_seed(0)
    pred, y = torch.randn(500, generator=g).to(device), torch.randn(500, generator=g).to(device)
    out = M.regression_metrics(pred, y)
    p, t = pred.double().cpu(), y.double().cpu()
    err = p - t
    assert out["mae"] == pytest.approx(float(err.abs().mean()), rel=1e-12)
    assert out["rmse"] == pytest.approx(math.sqrt(float((err ** 2).mean())), rel=1e-12)
    assert out["r2"] == pytest.approx(1 - float((err ** 2).sum()) / float(((t - t.mean()) ** 2).sum()), rel=1e-12)
    assert math.isnan(M.regression_metrics(pred, torch.ones(500, device=device))["r2"])

    pb = (torch.rand(300, 4, generator=g) < 0.5).to(device)
    yb = (torch.rand(300, 4, generator=g) < 0.5).to(device)
    out = M.multilabel_metrics(pb, yb)
    pc, yc = pb.cpu(), yb.cpu()
    tp, fp, fn = int((pc & yc).sum()), int((pc & ~yc).sum()), int((~pc & yc).sum())
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    assert out["micro_f1"] == pytest.approx(2 * prec * rec / (prec + rec), rel=1e-12)
    assert out["hamming_accuracy"] == pytest.approx(float((pc == yc).float().mean()), rel=1e-12)
    assert out["subset_accuracy"] == pytest.approx(float((pc == yc).all(1).float().mean()), rel=1e-12)
    assert set(map(type, out.values())) == {float}
