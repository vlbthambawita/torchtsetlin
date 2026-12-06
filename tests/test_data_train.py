
import pytest
import torch

import torchtsetlin as tt
from torchtsetlin.data import (
    AdaptiveThresholdEncoder,
    Binarizer,
    BitPlaneEncoder,
    BooleanTensorDataset,
    ColorThermometerEncoder,
    Compose,
    Flatten,
    HypervectorEncoder,
    OneHotEncoder,
    ThermometerEncoder,
    make_2d_noisy_xor,
    make_noisy_xor,
    make_parity,
    make_shapes,
    make_xor,
)


def test_synthetic_datasets():
    x, y = make_xor(10)
    assert x.shape == (10, 2) and y.tolist() == (x[:, 0] ^ x[:, 1]).long().tolist()
    x, y = make_noisy_xor(20, noise=0.5, seed=1)
    assert x.dtype == torch.bool and y.dtype == torch.long
    x, y = make_parity(20)
    assert set(y.tolist()) <= {0, 1}
    x, y = make_2d_noisy_xor(50, size=4)
    assert x.shape == (50, 1, 4, 4)
    x, y = make_shapes(10, size=6)
    assert x.shape == (10, 1, 6, 6) and x.sum(dim=(1, 2, 3)).min() >= 4


def test_thermometer_encoder():
    x = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0]])
    enc = ThermometerEncoder(3, strategy="uniform").fit(x)
    out = enc(x)
    assert out.shape == (5, 3) and out.dtype == torch.bool
    assert out.sum(1).tolist() == sorted(out.sum(1).tolist())  # monotone
    assert enc.output_size(1) == 3
    assert len(enc.feature_names(["v"])) == 3
    q = ThermometerEncoder(4, strategy="quantile").fit(torch.randn(200, 3))
    assert q(torch.randn(5, 3)).shape == (5, 12)
    assert q(torch.randn(5, 3), ).shape == (5, 12)
    u = ThermometerEncoder(2, strategy="unique").fit(torch.tensor([[1.0], [1.0], [2.0]]))
    assert u.thresholds.shape == (1, 2)
    with pytest.raises(RuntimeError):
        ThermometerEncoder(3)(torch.randn(2, 2))
    fixed = ThermometerEncoder(2, strategy="uniform", value_range=(0, 10))
    assert fixed(torch.tensor([[5.0, 9.0]])).int().tolist() == [[1, 0, 1, 1]]


def test_other_encoders():
    assert Binarizer(0.5)(torch.tensor([[0.2, 0.7]])).tolist() == [[False, True]]
    oh = OneHotEncoder().fit(torch.tensor([[0, 1], [2, 0]]))
    assert oh(torch.tensor([[2, 1]])).int().tolist() == [[0, 0, 1, 0, 1]]
    bp = BitPlaneEncoder(4)
    assert bp(torch.tensor([[9]])).int().tolist() == [[1, 0, 0, 1]]
    assert bp(torch.zeros(2, 3, 4, 4)).shape == (2, 12, 4, 4)
    assert BitPlaneEncoder(8, channel_dim=-1)(torch.ones(1, 2, 3, 1, dtype=torch.uint8)).shape == (1, 2, 3, 8)
    ad = AdaptiveThresholdEncoder(5, 2, "mean")
    img = torch.zeros(1, 1, 8, 8)
    img[0, 0, 2:6, 2:6] = 255
    out = ad(img)
    assert out.shape == (1, 1, 8, 8) and bool(out[0, 0, 3, 3]) and not bool(out[0, 0, 0, 0])
    with pytest.raises(ValueError):
        AdaptiveThresholdEncoder(4)
    ct = ColorThermometerEncoder(4)
    assert ct(torch.zeros(2, 3, 5, 5)).shape == (2, 12, 5, 5)
    hv = HypervectorEncoder(10, dim=64, n_bits=4, bind_position=True)
    out = hv(torch.tensor([[1, 2, -1]]))
    assert out.shape == (1, 64) and 4 <= int(out.sum()) <= 8
    comp = Compose(ThermometerEncoder(2, strategy="uniform"), Flatten())
    assert comp.fit_transform(torch.randn(4, 3)).shape == (4, 6)
    assert comp.output_size(3) == 6


def test_encoder_on_non_cpu_input_matches_cpu(device):
    """A CPU-resident encoder handed a CUDA tensor must not read the copy before it lands.

    ``as_float_tensor`` used to issue the device-to-host copy with ``non_blocking=True``, so the
    thresholding ran against pageable memory the transfer had not filled in yet and roughly 40%
    of the output bits were stale.

    The image has to be *built* on the device (leaving work queued on the stream) and be large
    enough that the copy does not finish by luck; allocating on the host and moving it across
    hides the bug, because a host-to-device copy synchronises anyway.
    """
    enc = ColorThermometerEncoder(4, value_range=(0.0, 255.0))
    for _ in range(3):
        img = torch.rand(256, 3, 32, 32, device=device) * 255
        assert torch.equal(enc(img), enc(img.cpu()))


def test_boolean_tensor_dataset():
    ds = BooleanTensorDataset([[1, 0], [0, 1]], [0, 1])
    assert ds.x.dtype == torch.bool and ds.y.dtype == torch.long and len(ds) == 2
    dr = BooleanTensorDataset([[1, 0]], [0.5], regression=True)
    assert dr.y.dtype == torch.float32


@pytest.mark.parametrize("regression", [False, True])
def test_boolean_tensor_dataset_rejects_different_lengths(regression):
    # issue #63: torch's TensorDataset does not catch this in torch 2.10
    with pytest.raises(ValueError, match="x has 3 samples but y has 2"):
        BooleanTensorDataset(torch.ones(3, 2), torch.zeros(2), regression=regression)
    with pytest.raises(ValueError, match="y has no"):
        BooleanTensorDataset(torch.ones(3, 2), torch.tensor(1), regression=regression)
    assert len(BooleanTensorDataset(torch.ones(3, 2), torch.zeros(3), regression=regression)) == 3


def test_trainer_rejects_x_and_y_of_different_lengths_before_any_update():
    x = torch.ones(5, 2, dtype=torch.bool)
    m = tt.TsetlinMachine(2, 2, 4, T=5)
    before = m.ta_state.clone()
    tr = tt.Trainer(m, batch_size=2, verbose=False)
    with pytest.raises(ValueError, match="x has 5 samples but y has 3"):
        tr.fit((x, torch.zeros(3, dtype=torch.long)), epochs=1)
    assert torch.equal(m.ta_state, before)
    with pytest.raises(ValueError, match="x has 5 samples but y has 3"):
        tr.evaluate((x, torch.zeros(3, dtype=torch.long)))
    r = tt.RegressionTsetlinMachine(2, 4, T=5, y_range=(0, 1))
    with pytest.raises(ValueError, match="x has 5 samples but y has 3"):
        tt.Trainer(r, verbose=False).fit((x, torch.zeros(3)), epochs=1)


def _fitted_encoders():
    g = torch.Generator().manual_seed(0)
    xf = torch.rand(40, 3, generator=g)
    xc = torch.randint(0, 4, (40, 2), generator=g)
    return [
        (lambda: tt.data.ThermometerEncoder(4), xf),
        (lambda: tt.data.ThermometerEncoder(4, strategy="unique"), xf),
        (lambda: tt.data.ThermometerEncoder(4, flatten=False), xf),
        (lambda: tt.data.OneHotEncoder(), xc),
        (lambda: tt.data.QuantileOneHotEncoder(3), xf),
        (lambda: tt.data.Compose(tt.data.ThermometerEncoder(4, flatten=False), tt.data.Flatten()), xf),
        (lambda: tt.data.Binarizer(0.4), xf),
        (lambda: tt.data.HypervectorEncoder(4, dim=32), xc),
        (lambda: tt.data.ColorThermometerEncoder(3, value_range=(0, 1)), xf.reshape(10, 3, 2, 2)),
        (lambda: tt.data.AdaptiveThresholdEncoder(3), xf.reshape(10, 3, 2, 2)),
    ]


@pytest.mark.parametrize("case", range(10))
def test_a_fitted_encoder_loads_into_a_fresh_one(case, tmp_path, device):
    # issue #57: ThermometerEncoder and OneHotEncoder raised a size mismatch
    make, x = _fitted_encoders()[case]
    enc = make().fit(x)
    want = enc(x)
    torch.save(enc.state_dict(), tmp_path / "enc.pt")
    fresh = make().to(device)
    fresh.load_state_dict(torch.load(tmp_path / "enc.pt", weights_only=True))
    assert fresh.device.type == device.type
    assert torch.equal(fresh(x.to(device)).cpu(), want)


def test_encoder_checkpoints_that_do_not_fit_are_refused():
    x = torch.rand(20, 3)
    wide = tt.data.ThermometerEncoder(8).fit(x).state_dict()
    with pytest.raises(RuntimeError, match="8 bits per feature, this encoder has n_bits=2"):
        tt.data.ThermometerEncoder(2).load_state_dict(wide)
    # an encoder that already holds values keeps its shape
    fitted = tt.data.ThermometerEncoder(8).fit(x[:, :2])
    with pytest.raises(RuntimeError, match="size mismatch"):
        fitted.load_state_dict(wide)
    assert fitted.thresholds.shape == (2, 8)
    oh = tt.data.OneHotEncoder().fit(torch.randint(0, 3, (9, 2)))
    with pytest.raises(RuntimeError, match="size mismatch"):
        oh.load_state_dict(tt.data.OneHotEncoder().fit(torch.randint(0, 3, (9, 3))).state_dict())
    with pytest.raises(RuntimeError, match="size mismatch"):
        tt.data.HypervectorEncoder(4, dim=64).load_state_dict(tt.data.HypervectorEncoder(4, dim=32).state_dict())
    with pytest.raises(RuntimeError, match="size mismatch"):
        tt.data.HypervectorEncoder(8, dim=32).load_state_dict(tt.data.HypervectorEncoder(4, dim=32).state_dict())
    # an unfitted encoder saved and loaded stays unfitted
    blank = tt.data.ThermometerEncoder(4)
    blank.load_state_dict(tt.data.ThermometerEncoder(4).state_dict())
    assert not blank.is_fitted


def test_one_hot_rejects_unknown_categories_by_default():
    # issue #56: 5 used to light the last category and -1 the first
    enc = tt.data.OneHotEncoder().fit(torch.tensor([[0, 1], [1, 0], [2, 1]]))
    assert enc(torch.tensor([[2, 1]])).int().tolist() == [[0, 0, 1, 0, 1]]  # in range: unchanged
    with pytest.raises(ValueError, match=r"unknown category 5 in column 0 \(row 1\).*0\.\.2"):
        enc(torch.tensor([[0, 0], [5, 1]]))
    with pytest.raises(ValueError, match="unknown category -1 in column 1"):
        enc(torch.tensor([[0, -1]]))
    with pytest.raises(ValueError, match="handle_unknown"):
        tt.data.OneHotEncoder(handle_unknown="clamp")


def test_one_hot_ignore_gives_unknown_categories_no_bit(device):
    enc = tt.data.OneHotEncoder(n_categories=[3, 2], handle_unknown="ignore").to(device)
    x = torch.tensor([[5, 1], [-1, 0], [2, 7]], device=device)
    assert enc(x).int().tolist() == [[0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0]]


def test_quantile_one_hot_unknown_categories():
    x = torch.tensor([[0.1, 0], [0.5, 2], [0.9, 1], [0.3, 1]])
    new = torch.tensor([[0.2, 5.0], [0.7, -1.0], [99.0, 1.0]])  # 99.0: a binned column has no unknowns
    enc = tt.data.QuantileOneHotEncoder(2, categorical=[False, True]).fit(x)
    assert enc(x).sum(dim=1).tolist() == [2, 2, 2, 2]
    with pytest.raises(ValueError, match="unknown category 5 in column 1"):
        enc(new)
    with pytest.raises(ValueError, match="unknown category 5 in column 1"):
        enc.bins(new)
    ig = tt.data.QuantileOneHotEncoder(2, categorical=[False, True], handle_unknown="ignore").fit(x)
    assert ig(new).int().tolist() == [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 1, 0, 1, 0]]
    assert ig.bins(new).tolist() == [[0, -1], [1, -1], [1, 1]]
    assert torch.equal(ig(x), enc(x))
    with pytest.raises(ValueError, match="handle_unknown"):
        tt.data.QuantileOneHotEncoder(2, handle_unknown="clamp")


def test_unknown_categories_on_cuda_fail_a_device_side_assertion():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    import subprocess
    import sys

    # a failed device-side assertion poisons the CUDA context: run it in its own process
    code = (
        "import torch, torchtsetlin as tt\n"
        "enc = tt.data.OneHotEncoder(n_categories=[3]).cuda()\n"
        "enc(torch.tensor([[1]], device='cuda')); torch.cuda.synchronize(); print('in-range ok')\n"
        "enc(torch.tensor([[5]], device='cuda')); torch.cuda.synchronize(); print('NOT REACHED')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert "in-range ok" in out.stdout and "NOT REACHED" not in out.stdout
    assert out.returncode != 0


def test_encoders_check_the_feature_count():
    # issue #61: a broadcast error, an IndexError, or silently a wrong encoding
    x = torch.rand(20, 3)
    th = tt.data.ThermometerEncoder(2).fit(x)
    with pytest.raises(ValueError, match="ThermometerEncoder was fitted on 3 features, got 4"):
        th(torch.rand(5, 4))
    one = tt.data.ThermometerEncoder(2).fit(x[:, :1])
    with pytest.raises(ValueError, match="fitted on 1 features, got 4"):
        one(torch.rand(5, 4))
    # thresholds from a value_range do not depend on the data: one row serves any width
    lazy = tt.data.ThermometerEncoder(2, strategy="uniform", value_range=(0, 3))
    assert lazy(x[:, :1]).shape == (20, 2)
    assert lazy(torch.tensor([[0.5, 1.5, 2.5]])).int().tolist() == [[0, 0, 1, 0, 1, 1]]
    wide = tt.data.ThermometerEncoder(2, strategy="uniform", value_range=(0, 3))
    wide(x)
    with pytest.raises(ValueError, match="fitted on 3 features, got 4"):
        wide(torch.rand(5, 4))
    # one row of thresholds given by the caller is shared by every feature
    shared = tt.data.ThermometerEncoder(2, thresholds=torch.tensor([[0.3, 0.6]]))
    assert shared(torch.tensor([[0.5, 0.7, 0.1]])).int().tolist() == [[1, 0, 1, 1, 0, 0]]
    # images are flattened, so the count is over all pixels
    img = tt.data.ThermometerEncoder(2, flatten=False).fit(torch.rand(6, 1, 4, 4))
    assert img(torch.rand(2, 1, 4, 4)).shape == (2, 1, 4, 4, 2)
    with pytest.raises(ValueError, match="fitted on 16 features, got 25"):
        img(torch.rand(2, 1, 5, 5))

    q = tt.data.QuantileOneHotEncoder(3).fit(x)
    for call in (q, q.bins):
        with pytest.raises(ValueError, match="QuantileOneHotEncoder was fitted on 3 features, got 4"):
            call(torch.rand(5, 4))
        with pytest.raises(ValueError, match=r"expects \(N, F\) input"):
            call(torch.rand(5))

    oh = tt.data.OneHotEncoder().fit(torch.randint(0, 3, (9, 3)))
    for width in (2, 4):  # 4 columns used to drop the last one silently
        with pytest.raises(ValueError, match=f"OneHotEncoder was fitted on 3 features, got {width}"):
            oh(torch.zeros(5, width, dtype=torch.long))


@pytest.mark.parametrize("strategy", ["quantile", "uniform", "unique"])
def test_thermometer_fit_rejects_nan(strategy):
    # issue #58: NaN thresholds, and then every bit of the column False
    x = torch.tensor([[1.0, 1.0], [2.0, float("nan")], [3.0, 3.0]])
    with pytest.raises(ValueError, match=r"does not accept NaN \(column 1\)"):
        tt.data.ThermometerEncoder(2, strategy=strategy).fit(x)
    with pytest.raises(ValueError, match="NaN"):
        tt.data.thermometer_thresholds(x, 2, strategy)
    clean = tt.data.ThermometerEncoder(2, strategy=strategy).fit(x[:, :1])
    assert not torch.isnan(clean.thresholds).any()


def test_thermometer_with_a_value_range_does_not_read_the_data():
    x = torch.tensor([[1.0], [float("nan")], [3.0]])
    enc = tt.data.ThermometerEncoder(3, strategy="uniform", value_range=(0, 4)).fit(x)
    assert enc.thresholds.tolist() == [[1.0, 2.0, 3.0]]
    with pytest.raises(ValueError, match="strategy must be"):
        tt.data.thermometer_thresholds(x, 2, "median")


def test_hypervector_encoder_names_an_out_of_vocabulary_token():
    # issue #60: a bare IndexError from indexing
    enc = tt.data.HypervectorEncoder(vocab_size=4, dim=16, n_bits=2)
    with pytest.raises(ValueError, match="token id 7 is >= vocab_size=4"):
        enc(torch.tensor([[1, 7]]))
    with pytest.raises(ValueError, match="token id 4 is >= vocab_size=4"):
        enc([4])
    ok = enc(torch.tensor([[0, 3, -1], [-1, -1, -5]]))  # any negative id is padding
    assert torch.equal(ok[0], enc.table[0] | enc.table[3]) and not ok[1].any()
    assert enc(torch.empty(2, 0, dtype=torch.long)).shape == (2, 16)


def test_bitplane_encoder_negative_values_are_twos_complement_bits():
    # issue #59: documented, and the int8 case must keep working
    pixels = torch.tensor([[200, 0, 127, 128, 255]], dtype=torch.uint8)
    assert torch.equal(BitPlaneEncoder(8)(pixels.to(torch.int8)), BitPlaneEncoder(8)(pixels))
    assert BitPlaneEncoder(3)(torch.tensor([[-1]])).int().tolist() == [[1, 1, 1]]
    assert BitPlaneEncoder(3)(torch.tensor([[9, 5]])).int().tolist() == [[0, 0, 1, 1, 0, 1]]  # overflow drops high bits


def test_trainer_fit_evaluate_predict(tmp_path, device):
    x, y = make_noisy_xor(1500, noise=0.4, seed=0)
    xt, yt = make_noisy_xor(500, noise=0.0, seed=1)
    m = tt.TsetlinMachine(12, 2, 20, T=15, s=3.9, n_states=50)
    ckpt = tmp_path / "best.pt"
    csv = tmp_path / "log.csv"
    calls = []
    trainer = tt.Trainer(
        m,
        device=device,
        batch_size=10,
        verbose=False,
        callbacks=[
            tt.EarlyStopping(patience=100),
            tt.ModelCheckpoint(str(ckpt)),
            tt.CSVLogger(str(csv)),
            tt.StateSummaryLogger(),
            tt.LambdaCallback(on_epoch_end=lambda e, logs: calls.append(e)),
            tt.HyperparameterSchedule("s", lambda e: 3.9),
        ],
        metrics={"margin": lambda votes, y: float(tt.metrics.vote_margin(votes).mean())},
    )
    hist = trainer.fit((x, y), epochs=12, val_data=(xt, yt))
    assert len(hist) == 12 and calls == list(range(12))
    # this configuration reaches 0.72 +- 0.06 over seeds after 12 epochs; the test checks the
    # trainer plumbing, so it only asks for clear learning
    assert hist["val_accuracy"][-1] > 0.6
    assert "val_margin" in hist.keys() and "included_literals_mean" in hist.keys()
    assert ckpt.exists() and csv.exists()
    assert trainer.test((xt, yt))["test_accuracy"] > 0.6
    pred = trainer.predict((xt, yt))
    assert pred.shape == (500,)
    votes = trainer.predict(xt, return_votes=True)
    assert votes.shape == (500, 2)
    best, epoch = hist.best("val_accuracy")
    assert 0 <= epoch < 12 and best >= hist["val_accuracy"][-1] - 1e-9


def test_trainer_dataloader_and_early_stop():
    from torch.utils.data import DataLoader, TensorDataset

    x, y = make_noisy_xor(400, seed=0)
    loader = DataLoader(TensorDataset(x, y), batch_size=20, shuffle=True)
    m = tt.TsetlinMachine(12, 2, 10, T=5, n_states=20)
    tr = tt.Trainer(m, verbose=False, callbacks=[tt.EarlyStopping(monitor="val_accuracy", patience=1, restore_best=True)])
    hist = tr.fit(loader, epochs=50, val_data=DataLoader(TensorDataset(x, y), batch_size=100))
    assert len(hist) < 50  # early stopping kicked in
    assert tr.evaluate(loader)["accuracy"] >= 0.0


def test_trainer_regression_and_multilabel():
    x = torch.randint(0, 2, (300, 6)).bool()
    yr = x[:, :2].float().sum(1)
    r = tt.RegressionTsetlinMachine(6, 20, T=10, y_range=(0, 2))
    h = tt.Trainer(r, verbose=False).fit((x, yr), epochs=2, val_data=(x, yr))
    assert {"val_mae", "val_rmse", "val_r2", "batch_mae"} <= set(h.epochs[-1])
    ml = tt.CoalescedTsetlinMachine(6, 2, 10, T=5, multi_label=True)
    ym = x[:, :2]
    h = tt.Trainer(ml, verbose=False).fit((x, ym), epochs=2, val_data=(x, ym))
    assert "val_hamming_accuracy" in h.epochs[-1]
    assert tt.evaluate(ml, (x, ym))["hamming_accuracy"] >= 0
    assert tt.predict(ml, x).shape == (300, 2)


def test_metrics():
    votes = torch.tensor([[2.0, -1.0], [-1.0, 3.0], [1.0, 0.0]])
    y = torch.tensor([0, 1, 1])
    assert abs(tt.metrics.accuracy(votes, y) - 2 / 3) < 1e-6
    cm = tt.metrics.confusion_matrix(votes, y)
    assert cm.tolist() == [[1, 0], [1, 1]]
    prf = tt.metrics.precision_recall_f1(cm)
    assert prf["recall"][0] == 1.0
    assert "macro avg" in tt.metrics.classification_report(votes, y, ["a", "b"])
    rm = tt.metrics.regression_metrics(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 3.0]))
    assert abs(rm["mae"] - 0.5) < 1e-6
    curve = tt.metrics.trustworthiness_curve(votes, y, n_levels=3)
    assert curve["accuracy"].shape == (3,)
    assert 0 <= tt.metrics.expected_calibration_error(torch.softmax(votes, 1), y) <= 1


def test_interpret(device):
    x, y = make_noisy_xor(400, seed=0, device=device)
    m = tt.TsetlinMachine(12, 2, 10, T=5, n_states=20).to(device)
    for _ in range(5):
        m.update(x, y)
    act = tt.interpret.clause_activity(m, x, y)
    assert act.shape == (2, 20)
    cp = tt.interpret.clause_precision(m, x, y)
    assert cp["precision"].shape == (20,)
    gi = tt.interpret.global_feature_importance(m)
    assert gi.shape == (2, 24)
    li = tt.interpret.local_feature_importance(m, x[:3])
    assert li.shape == (3, 24)
    agg = tt.interpret.aggregate_literal_importance(gi[0], groups=[0] * 6 + [1] * 6)
    assert agg.shape == (2,)
    ex = tt.interpret.explain(m, x[0])
    assert ex.prediction in (0, 1) and isinstance(str(ex), str)
    assert tt.interpret.rules(m) == m.rules()


def test_viz_smoke():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    x, y = make_noisy_xor(200, seed=0)
    m = tt.TsetlinMachine(12, 2, 10, T=5, n_states=20, weighted=True)
    h = tt.Trainer(m, verbose=False).fit((x, y), epochs=2, val_data=(x, y))
    tt.viz.plot_history(h)
    tt.viz.plot_confusion_matrix(tt.metrics.confusion_matrix(m(x), y), ["a", "b"], normalize=True)
    tt.viz.plot_clause_memory(m, 0)
    tt.viz.plot_ta_states(m, clauses=[0, 1])
    tt.viz.plot_literal_frequency(m, top_k=5)
    tt.viz.plot_feature_importance(tt.interpret.global_feature_importance(m, 0), m.literal_names())
    tt.viz.plot_votes(m(x), y)
    tt.viz.plot_trustworthiness(tt.metrics.trustworthiness_curve(m(x), y))
    tt.viz.plot_clause_weights(m)
    xs, ys = make_shapes(50)
    c = tt.ConvTsetlinMachine(2, 4, T=2, patch_size=3)
    c.update(xs, ys)
    tt.viz.plot_conv_clause(c, 0)
    tt.viz.plot_conv_clauses(c, [0, 1, 2, 3], ncols=2)
    matplotlib.pyplot.close("all")


# --------------------------------------------- segmentation custom metrics (#48, #50)
def test_segmentation_custom_metrics_skip_ignored_pixels():
    m = tt.SegmentationTsetlinMachine(2, 2, T=2, patch_size=1, input_shape=(1, 2, 2), ignore_index=255)
    seen = {}

    def custom(p, y):
        seen["pred"], seen["y"] = p.clone(), y.clone()
        return float((p == y).float().mean())

    t = tt.Trainer(m, verbose=False, metrics={"custom_acc": custom})
    y = torch.tensor([[[0, 0], [255, 255]]])
    out = t.evaluate((torch.zeros(1, 1, 2, 2), y))
    assert out["custom_acc"] == out["pixel_accuracy"] == 1.0
    assert seen["y"].tolist() == [0, 0]

    plain = tt.SegmentationTsetlinMachine(2, 2, T=2, patch_size=1, input_shape=(1, 2, 2))
    t2 = tt.Trainer(plain, verbose=False, metrics={"custom_acc": custom})
    t2.evaluate((torch.zeros(1, 1, 2, 2), torch.tensor([[[0, 0], [1, 1]]])))
    assert seen["y"].tolist() == [0, 0, 1, 1]


def test_multilabel_segmentation_custom_metrics_reach_the_logs(device):
    m = tt.CoalescedSegmentationTsetlinMachine(
        2, 4, T=2, multi_label=True, patch_size=1, input_shape=(1, 2, 2)).to(device)
    seen = {}

    def custom(p, y):
        seen["shapes"] = (tuple(p.shape), tuple(y.shape), p.dtype, y.dtype, p.device)
        return float((p == y).float().mean())

    stopper = tt.EarlyStopping(monitor="val_custom", patience=1, mode="max")
    t = tt.Trainer(m, verbose=False, metrics={"custom": custom}, callbacks=[stopper])
    x = torch.zeros(3, 1, 2, 2, dtype=torch.bool, device=device)
    y = torch.zeros(3, 2, 2, 2, dtype=torch.bool, device=device)
    out = t.evaluate((x, y))
    assert out["custom"] == out["hamming_accuracy"]
    assert seen["shapes"][:4] == ((12, 2), (12, 2), torch.bool, torch.bool)
    assert seen["shapes"][4].type == device.type
    hist = t.fit((x, y), epochs=4, val_data=(x, y))
    assert all(v is not None for v in hist["val_custom"])
    assert stopper.best_epoch >= 0  # the callback saw the monitored value


# ------------------------------------------------------- segmentation loader (#37)
class _ChangingPairs(torch.utils.data.Dataset):
    """Every access returns a new, internally consistent pair (value = call count)."""

    def __init__(self, n=5, extra=False):
        self.n, self.extra, self.calls = n, extra, []

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        self.calls.append(i)
        v = len(self.calls)
        out = (torch.full((3, 2, 2), v, dtype=torch.uint8), torch.full((1, 2, 2), v, dtype=torch.uint8))
        return out + ({"meta": i},) if self.extra else out


def _skip_without_torchvision():
    # A torchvision built for another torch raises RuntimeError on import, not ImportError.
    try:
        import torchvision  # noqa: F401
    except Exception as e:  # pragma: no cover - depends on the environment
        pytest.skip(f"torchvision unusable: {e}")


@pytest.mark.parametrize("error", [
    RuntimeError("operator torchvision::nms does not exist"),      # built for another torch
    AttributeError("partially initialized module 'torchvision'"),  # a second attempt
    ModuleNotFoundError("No module named 'torchvision'", name="torchvision"),
])
def test_image_loaders_explain_an_unusable_torchvision(monkeypatch, error):
    # issue #55: the PyPI torchvision next to a CPU-only torch raises RuntimeError on import
    import importlib

    from torchtsetlin.datasets import loaders

    real = importlib.import_module

    def broken(name, *args, **kwargs):
        if name.startswith("torchvision"):
            raise error
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", broken)
    hint = "needs torchvision, which is not installed" if isinstance(error, ModuleNotFoundError) else "importing it failed"
    with pytest.raises(ImportError, match=hint):
        loaders.load_mnist_boolean("unused")
    with pytest.raises(ImportError, match=hint):
        loaders.load_voc_segmentation_boolean("unused")
    pairs = torch.utils.data.TensorDataset(torch.zeros(1, 3, 4, 4), torch.zeros(1, 1, 4, 4))
    with pytest.raises(ImportError, match=hint):
        loaders.load_segmentation_boolean(pairs, size=2)


def test_segmentation_loader_reads_each_sample_once_and_keeps_pairs_aligned():
    from torchtsetlin.data import load_segmentation_boolean

    ds = _ChangingPairs()
    x, y = load_segmentation_boolean(ds, encoder=lambda t: t)
    assert ds.calls == [0, 1, 2, 3, 4]
    assert torch.equal((x[:, 0, 0, 0] * 255).round().long(), y[:, 0, 0])
    ds = _ChangingPairs()
    load_segmentation_boolean(ds, encoder=lambda t: t, max_samples=3)
    assert ds.calls == [0, 1, 2]
    x, y = load_segmentation_boolean(_ChangingPairs(n=2, extra=True), encoder=lambda t: t)
    assert x.shape == (2, 3, 2, 2) and y.shape == (2, 2, 2)


def test_segmentation_loader_resizes_and_remaps():
    _skip_without_torchvision()
    from torchtsetlin.data import load_segmentation_boolean

    class Pairs(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, i):
            mask = torch.zeros(1, 8, 8, dtype=torch.uint8)
            mask[:, :, 4:] = 3
            mask[:, 0, 0] = 7
            return torch.zeros(3, 8, 8, dtype=torch.uint8), mask

    x, y = load_segmentation_boolean(Pairs(), size=4, remap={0: 0, 3: 1})
    assert x.shape[0] == 2 and tuple(x.shape[2:]) == (4, 4) and y.shape == (2, 4, 4)
    assert set(y.unique().tolist()) <= {0, 1, 255}
    assert set(y[:, :, 2:].unique().tolist()) == {1}


def test_bitplane_encoder_honours_channel_dim():
    """Issue #47: ``channel_dim`` was ignored; bits always went into dimension 1."""
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (2, 3, 5, 4), generator=g, dtype=torch.uint8)  # (N, C, H, W)
    first = BitPlaneEncoder(8)(x)
    # default: channel by channel, most significant bit first (unchanged behaviour)
    ref = torch.stack([(x.long() >> (7 - k)) & 1 for k in range(8)], dim=2).flatten(1, 2).bool()
    assert torch.equal(first, ref)
    last = x.permute(0, 2, 3, 1).contiguous()  # (N, H, W, C)
    for cd in (-1, 3):
        out = BitPlaneEncoder(8, channel_dim=cd)(last)
        assert out.shape == (2, 5, 4, 24)
        assert torch.equal(out, first.permute(0, 2, 3, 1))
    mid = x.permute(0, 2, 1, 3).contiguous()  # (N, H, C, W)
    assert torch.equal(BitPlaneEncoder(8, channel_dim=2)(mid), first.permute(0, 2, 1, 3))
    for cd in (0, -4, 4, -5):
        with pytest.raises(ValueError):
            BitPlaneEncoder(8, channel_dim=cd)(x)
    # 2-D input is tabular and ignores channel_dim
    tab = torch.tensor([[9, 3]])
    assert torch.equal(BitPlaneEncoder(4, channel_dim=-1)(tab), BitPlaneEncoder(4)(tab))


@pytest.mark.parametrize("start_training", [False, True])
def test_trainer_evaluate_and_predict_keep_the_model_mode(start_training):
    """Issue #41: evaluate / predict left the model in train() mode whatever it was in."""
    m = tt.TsetlinMachine(1, 2, 2, T=1)
    m.ta_state[3, 0] = m.n_states  # an empty clause and a matching negative one: modes differ
    m._refresh_include()
    m.train(start_training)
    x, y = torch.ones(1, 1), torch.zeros(1, dtype=torch.long)
    before = m(x)
    trainer = tt.Trainer(m, verbose=False)
    for call in (
        lambda: trainer.evaluate((x, y)),
        lambda: trainer.predict(x),
        lambda: trainer.predict(x, return_votes=True),
        lambda: trainer.predict((x, y)),
    ):
        call()
        assert m.training is start_training
        assert torch.equal(m(x), before)
    with pytest.raises(ValueError):
        trainer.evaluate((torch.ones(1, 5), y))  # wrong feature count
    assert m.training is start_training


def test_integer_encoders_take_tensors_arrays_and_lists_alike(device):
    """Issue #38: OneHot / BitPlane / Hypervector went through NumPy and rejected CUDA tensors."""
    import numpy as np

    rows = [[0, 2], [1, 0], [2, 1]]
    ref_oh = OneHotEncoder().fit(rows)
    ref_bp = BitPlaneEncoder(4)(rows)
    hv = HypervectorEncoder(3, dim=64, n_bits=4, bind_position=True)
    ref_hv = hv(rows)
    for x in (np.asarray(rows), torch.tensor(rows), torch.tensor(rows, device=device)):
        oh = OneHotEncoder().fit(x)
        assert oh.n_categories.tolist() == ref_oh.n_categories.tolist()
        assert torch.equal(oh(x).cpu(), ref_oh(rows))
        assert torch.equal(ref_oh(x).cpu(), ref_oh(rows))  # a CPU encoder takes any input
        bp = BitPlaneEncoder(4)(x)
        assert torch.equal(bp.cpu(), ref_bp)
        if isinstance(x, torch.Tensor):
            assert bp.device == x.device  # no buffers: encoded where the data is
        assert torch.equal(hv(x).cpu(), ref_hv)
        assert torch.equal(HypervectorEncoder(3, dim=64, n_bits=4, bind_position=True).to(device)(x).cpu(), ref_hv)
    # built on the device (work still queued) rather than moved there
    for _ in range(3):
        big = torch.randint(0, 3, (4096, 8), device=device)
        assert torch.equal(ref_oh.fit(big)(big).cpu(), ref_oh(big.cpu()))
        assert torch.equal(hv(big).cpu(), hv(big.cpu()))


def test_regression_dataset_keeps_device_targets(device):
    """Issue #38: regression targets already on the device went through NumPy."""
    ds = BooleanTensorDataset(
        torch.zeros(2, 2, device=device), torch.tensor([1.5, 2.0], device=device), regression=True
    )
    assert ds.y.dtype == torch.float32 and ds.y.device == ds.x.device
    assert ds.y.tolist() == [1.5, 2.0]
    assert BooleanTensorDataset([[1, 0]], [0.5], regression=True).y.tolist() == [0.5]
