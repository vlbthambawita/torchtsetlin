"""Dense (per-pixel) segmentation models, metrics and the context helpers around them."""

import io

import pytest
import torch

import torchtsetlin as tt
from torchtsetlin.data import make_scenes, make_segmentation_shapes


def _rng_state(device):
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    return torch.random.get_rng_state()


def _train(model, x, y, epochs=8, bs=8):
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(x.shape[0], device=x.device)
        for i in range(0, x.shape[0], bs):
            j = perm[i : i + bs]
            model.update(x[j], y[j])
    model.eval()
    return model


# ------------------------------------------------------------------------------ learning
def test_dense_learns_solid_regions(device):
    """A disc interior and a ring interior look identical pixel by pixel, so the model has
    to use the neighbourhood. If mIoU does not clear chance, the feedback path is broken."""
    x, y = make_segmentation_shapes(120, size=16, seed=0, device=device)
    xt, yt = make_segmentation_shapes(60, size=16, seed=1, device=device)
    m = tt.SegmentationTsetlinMachine(
        3, n_clauses=100, T=30, s=5.0, patch_size=5, weighted=True, n_states=100
    ).to(device)
    _train(m, x, y, epochs=10)
    pred = m.predict(xt)
    assert tt.metrics.pixel_accuracy(pred, yt) > 0.88
    assert tt.metrics.mean_iou(pred, yt, n_classes=3) > 0.55


def test_position_literals_help_when_layout_is_stable(device):
    """On scenes with a horizon the vertical position is real information, and the model
    should be able to use it — this pins that the position literals reach the clauses."""
    rgb, lab = make_scenes(60, 32, seed=0, device=device)
    enc = tt.data.ColorThermometerEncoder(n_bits=2, value_range=(0.0, 1.0)).to(device)
    x = enc(rgb).float()
    scores = {}
    for pos in (False, 8):
        tt.seed_everything(0)
        m = tt.SegmentationTsetlinMachine(
            4, n_clauses=120, T=40, s=10.0, patch_size=3, position_encoding=pos,
            weighted=True, n_states=100,
        ).to(device)
        _train(m, x[:45], lab[:45], epochs=6)
        scores[pos] = tt.metrics.mean_iou(m.predict(x[45:]), lab[45:], n_classes=4)
    assert scores[8] > scores[False]


def test_coalesced_segmentation_learns(device):
    x, y = make_segmentation_shapes(90, size=16, seed=0, device=device)
    m = tt.CoalescedSegmentationTsetlinMachine(
        3, n_clauses=200, T=30, s=5.0, patch_size=5, n_states=100
    ).to(device)
    _train(m, x, y, epochs=8)
    assert tt.metrics.pixel_accuracy(m.predict(x), y) > 0.80


def test_multi_label_segmentation(device):
    """Overlapping masks: a pixel may belong to several structures at once."""
    x, y = make_segmentation_shapes(60, size=16, seed=0, device=device)
    masks = torch.stack([(y == 1), (y == 2)], dim=1)  # (B, 2, H, W)
    m = tt.CoalescedSegmentationTsetlinMachine(
        2, n_clauses=150, T=25, s=5.0, patch_size=5, multi_label=True, n_states=100
    ).to(device)
    _train(m, x, masks, epochs=6)
    pred = m.predict(x)
    assert pred.shape == masks.shape and pred.dtype == torch.bool
    assert float((pred == masks).float().mean()) > 0.80


# ------------------------------------------------------------------------------- geometry
def test_padding_preserves_resolution(device):
    m = tt.SegmentationTsetlinMachine(3, 20, T=10, s=3.0, patch_size=5).to(device)
    x = torch.randint(0, 2, (2, 3, 13, 17), device=device).bool()
    m.update(x, torch.randint(0, 3, (2, 13, 17), device=device))
    m.eval()
    assert m.vote_map(x).shape == (2, 3, 13, 17)
    assert m.predict(x).shape == (2, 13, 17)
    assert m.output_shape() == (13, 17)


def test_stride_subsamples_the_label_map(device):
    """With stride 2 the output grid halves; full-resolution labels are subsampled to it."""
    m = tt.SegmentationTsetlinMachine(3, 20, T=10, s=3.0, patch_size=3, stride=2).to(device)
    x = torch.randint(0, 2, (2, 1, 16, 16), device=device).bool()
    y_full = torch.randint(0, 3, (2, 16, 16), device=device)
    m.update(x, y_full)  # accepts input-resolution labels
    m.eval()
    assert m.output_shape() == (8, 8)
    assert m.predict(x).shape == (2, 8, 8)
    m.update(x, y_full[:, ::2, ::2])  # and output-grid labels
    with pytest.raises(ValueError, match="label map"):
        m.update(x, torch.randint(0, 3, (2, 5, 5), device=device))


def test_valid_padding(device):
    m = tt.SegmentationTsetlinMachine(3, 20, T=10, s=3.0, patch_size=3, padding=0).to(device)
    x = torch.randint(0, 2, (2, 1, 12, 12), device=device).bool()
    m.update(x, torch.randint(0, 3, (2, 12, 12), device=device))
    m.eval()
    assert m.output_shape() == (10, 10)
    assert m.predict(x).shape == (2, 10, 10)


def test_feature_count_matches_geometry(device):
    m = tt.SegmentationTsetlinMachine(
        3, 20, T=10, s=3.0, patch_size=3, position_encoding=4, input_shape=(2, 16, 16)
    ).to(device)
    assert m.n_features == 2 * 3 * 3 + 4 + 4
    plain = tt.SegmentationTsetlinMachine(
        3, 20, T=10, s=3.0, patch_size=(3, 5), input_shape=(2, 16, 16)
    ).to(device)
    assert plain.n_features == 2 * 3 * 5


def test_single_image_and_single_plane_inputs(device):
    m = tt.SegmentationTsetlinMachine(3, 20, T=10, s=3.0, patch_size=3).to(device)
    x = torch.randint(0, 2, (4, 12, 12), device=device).bool()  # (B, H, W) -> one plane
    m.update(x, torch.randint(0, 3, (4, 12, 12), device=device))
    m.eval()
    assert m.predict(x).shape == (4, 12, 12)
    assert m.predict(x[0]).shape == (1, 12, 12)  # single (H, W) image


# ------------------------------------------------------------------------------- feedback
def test_ignore_index_produces_no_feedback(device):
    """Every label ignored -> the automata must not move at all."""
    m = tt.SegmentationTsetlinMachine(
        3, 20, T=10, s=3.0, patch_size=3, ignore_index=255, weighted=True
    ).to(device)
    x = torch.randint(0, 2, (4, 1, 12, 12), device=device).bool()
    m.update(x, torch.zeros(4, 12, 12, dtype=torch.long, device=device))  # initialise
    before = m.ta_state.clone()
    w_before = m.weights.clone()
    m.update(x, torch.full((4, 12, 12), 255, dtype=torch.long, device=device))
    assert torch.equal(m.ta_state, before)
    assert torch.equal(m.weights, w_before)


def test_ignore_index_partially(device):
    """Ignored pixels are dropped, the rest still learn."""
    m = tt.SegmentationTsetlinMachine(
        3, 20, T=10, s=3.0, patch_size=3, ignore_index=255
    ).to(device)
    x = torch.randint(0, 2, (4, 1, 12, 12), device=device).bool()
    y = torch.randint(0, 3, (4, 12, 12), device=device)
    m.update(x, y)
    before = m.ta_state.clone()
    y2 = y.clone()
    y2[:, 6:, :] = 255
    m.update(x, y2)
    assert not torch.equal(m.ta_state, before)


def test_coalesced_ignore_index_freezes_weights(device):
    m = tt.CoalescedSegmentationTsetlinMachine(
        3, 40, T=10, s=3.0, patch_size=3, ignore_index=255
    ).to(device)
    x = torch.randint(0, 2, (4, 1, 12, 12), device=device).bool()
    m.update(x, torch.zeros(4, 12, 12, dtype=torch.long, device=device))
    before, w_before = m.ta_state.clone(), m.weights.clone()
    m.update(x, torch.full((4, 12, 12), 255, dtype=torch.long, device=device))
    assert torch.equal(m.ta_state, before)
    assert torch.equal(m.weights, w_before), "coalesced weights ignored the mask"


def test_class_feedback_p_zero_silences_a_class(device):
    m = tt.SegmentationTsetlinMachine(3, 20, T=10, s=3.0, patch_size=3).to(device)
    x = torch.randint(0, 2, (4, 1, 12, 12), device=device).bool()
    m.update(x, torch.zeros(4, 12, 12, dtype=torch.long, device=device))
    m.set_class_feedback_p(torch.zeros(3))
    before = m.ta_state.clone()
    m.update(x, torch.randint(0, 3, (4, 12, 12), device=device))
    assert torch.equal(m.ta_state, before)
    with pytest.raises(ValueError):
        m.set_class_feedback_p(torch.ones(2))


def test_class_feedback_p_moves_with_the_model(device):
    """Regression (issue #1): `class_feedback_p` set before `.to(device)` must follow the model."""
    m = tt.SegmentationTsetlinMachine(
        3, 20, T=10, s=3.0, patch_size=3, input_shape=(1, 12, 12),
        class_feedback_p=torch.tensor([1.0, 0.5, 0.5]),
    ).to(device)
    assert m.class_feedback_p.device.type == device.type
    assert "class_feedback_p" not in m.state_dict()  # non-persistent: old checkpoints still load
    x = torch.randint(0, 2, (4, 1, 12, 12), device=device).bool()
    m.update(x, torch.randint(0, 3, (4, 12, 12), device=device))
    m.to("cpu")
    assert m.class_feedback_p.device.type == "cpu"
    m.update(x.cpu(), torch.randint(0, 3, (4, 12, 12)))


def test_segmentation_respects_max_included_literals(device):
    """Regression (issue #1): under budget_mode="hard" the clause-size budget must hold under
    batched dense feedback."""
    m = tt.SegmentationTsetlinMachine(
        3, 60, T=20, s=10.0, patch_size=3, input_shape=(3, 16, 16), max_included_literals=6,
        budget_mode="hard",
    ).to(device)
    x = torch.rand(20, 3, 16, 16, device=device) > 0.5
    y = torch.randint(0, 3, (20, 16, 16), device=device)
    for _ in range(2):
        for i in range(0, 20, 4):
            m.update(x[i:i + 4], y[i:i + 4])
            assert int(m.include_count.max()) <= 6


def test_patches_per_commit_changes_commit_count(device):
    """One commit per `patches_per_commit` pixels, so the automata move more often."""
    calls = {"n": 0}
    m = tt.SegmentationTsetlinMachine(
        3, 20, T=10, s=3.0, patch_size=3, patches_per_commit=16, input_shape=(1, 8, 8)
    ).to(device)
    real = m._commit
    m._commit = lambda acc: (calls.__setitem__("n", calls["n"] + 1), real(acc))[1]
    x = torch.randint(0, 2, (2, 1, 8, 8), device=device).bool()
    m.update(x, torch.randint(0, 3, (2, 8, 8), device=device))
    assert calls["n"] == 2 * 64 // 16


def test_committed_update_chunks_several_large_images():
    """LG-001: the (q, C) commit intermediates must not be budgeted per image.

    At 128 px with 600 clauses the forward bound holds one image per chunk; a committed
    update only keeps the literals of the chunk resident, so the whole batch fits.
    """
    m = tt.SegmentationTsetlinMachine(2, 300, T=100, patch_size=3, input_shape=(1, 128, 128))
    xb = torch.zeros(8, 1, 128, 128, dtype=torch.bool)
    assert m._chunk_size(xb) == 1  # forward() still needs P*C per image
    assert m._update_chunk_size(xb, 128) == 8
    assert m._update_chunk_size(xb, None) == 1  # one commit per chunk: P*C is resident
    m.max_chunk_elements = 2**20  # tiny budget: never below one image
    assert m._update_chunk_size(xb, 128) == 1


def test_shuffled_pixel_order_mixes_images_in_commits(device):
    """pixel_order="shuffle" draws commits from the whole chunk, not one image at a time."""
    m = tt.SegmentationTsetlinMachine(
        4, 10, T=10, s=3.0, patch_size=3, patches_per_commit=16, input_shape=(1, 8, 8),
        pixel_order="shuffle",
    ).to(device)
    seen = []
    real = m._accumulate_literals
    m._accumulate_literals = lambda lit, y, acc: (seen.append(y.clone()), real(lit, y, acc))[1]
    x = torch.randint(0, 2, (4, 1, 8, 8), device=device).bool()
    y = torch.arange(4, device=device).view(4, 1, 1).expand(4, 8, 8)  # label = image index
    m.update(x, y)
    assert len(seen) == 4 * 64 // 16
    assert torch.equal(torch.cat(seen).sort().values, y.reshape(-1).sort().values)
    assert any(len(w.unique()) > 1 for w in seen)
    assert "pixel_order='shuffle'" in repr(m)


def test_shuffled_update_returns_row_major_votes(device):
    """Votes come back in (image, patch) order whatever order the pixels were fed in."""
    kw = dict(patch_size=3, input_shape=(1, 6, 6), patches_per_commit=None)
    m = tt.SegmentationTsetlinMachine(3, 20, T=10, s=3.0, pixel_order="shuffle", **kw).to(device)
    x = torch.randint(0, 2, (3, 1, 6, 6), device=device).bool()
    y = torch.randint(0, 3, (3, 6, 6), device=device)
    m.update(x, y)  # move away from the all-empty initial state
    m.train()
    expected = m(x)
    assert torch.equal(m.update(x, y), expected)  # one commit: votes all precede feedback
    with pytest.raises(ValueError, match="pixel_order"):
        tt.SegmentationTsetlinMachine(3, 20, T=10, pixel_order="random")


def test_sequential_mode_commits_per_pixel(device):
    calls = {"n": 0}
    m = tt.SegmentationTsetlinMachine(
        3, 10, T=10, s=3.0, patch_size=3, input_shape=(1, 6, 6), feedback_mode="sequential"
    ).to(device)
    real = m._commit
    m._commit = lambda acc: (calls.__setitem__("n", calls["n"] + 1), real(acc))[1]
    x = torch.randint(0, 2, (1, 1, 6, 6), device=device).bool()
    m.update(x, torch.randint(0, 3, (1, 6, 6), device=device))
    assert calls["n"] == 36


# ----------------------------------------------------------------------------- inference
def test_vote_map_matches_forward_and_predict(device):
    m = tt.SegmentationTsetlinMachine(4, 30, T=10, s=3.0, patch_size=3).to(device)
    x = torch.randint(0, 2, (3, 2, 10, 10), device=device).bool()
    m.update(x, torch.randint(0, 4, (3, 10, 10), device=device))
    m.eval()
    folded = m(x)  # (B*P, K)
    assert folded.shape == (3 * 100, 4)
    vm = m.vote_map(x)
    assert torch.equal(vm, folded.view(3, 10, 10, 4).permute(0, 3, 1, 2))
    assert torch.equal(m.predict(x), vm.argmax(dim=1))


def test_train_eval_mode_empty_clause_semantics(device):
    """An empty clause is True while learning and False when predicting; forgetting
    model.eval() silently changes every pixel."""
    m = tt.SegmentationTsetlinMachine(3, 21, T=10, s=3.0, patch_size=3, input_shape=(1, 8, 8)).to(device)
    x = torch.randint(0, 2, (2, 1, 8, 8), device=device).bool()
    assert int(m.include_count.sum()) == 0  # fresh model: every clause is empty
    m.train()
    lits = m._encode(m._coerce_input(x))
    assert m.clause_outputs(lits).all(), "empty clauses must be True while learning"
    train_votes = m(x)
    m.eval()
    assert not m.clause_outputs(lits).any(), "empty clauses must be False when predicting"
    assert float(m(x).abs().sum()) == 0.0  # nothing fires -> no votes
    # 21 clauses/class split 11 positive / 10 negative, so training mode nets +1 per class
    assert not torch.equal(train_votes, m(x))


def test_prediction_is_rng_free(device):
    """Dense prediction must never consume randomness — no patch is drawn outside feedback."""
    m = tt.SegmentationTsetlinMachine(3, 20, T=10, s=3.0, patch_size=3).to(device)
    x = torch.randint(0, 2, (4, 1, 10, 10), device=device).bool()
    m.update(x, torch.randint(0, 3, (4, 10, 10), device=device))
    m.eval()
    before = _rng_state(device)
    first = m.vote_map(x)
    assert torch.equal(_rng_state(device), before), "vote_map() consumed randomness"
    assert torch.equal(m.vote_map(x), first)


def test_chunking_does_not_change_predictions(device):
    """Tiny chunk budgets must only change memory use, never the answer."""
    m = tt.SegmentationTsetlinMachine(3, 40, T=10, s=3.0, patch_size=3).to(device)
    x = torch.randint(0, 2, (6, 1, 12, 12), device=device).bool()
    m.update(x, torch.randint(0, 3, (6, 12, 12), device=device))
    m.eval()
    full = m.vote_map(x)
    m.max_chunk_elements = 2**12  # forces one image per chunk
    assert m._chunk_size(m._coerce_input(x)) < 6
    assert torch.equal(m.vote_map(x), full)


def test_clause_map_localises_clauses(device):
    m = tt.SegmentationTsetlinMachine(3, 20, T=10, s=3.0, patch_size=3).to(device)
    x = torch.randint(0, 2, (2, 1, 10, 10), device=device).bool()
    m.update(x, torch.randint(0, 3, (2, 10, 10), device=device))
    m.eval()
    assert m.clause_map(x).shape == (2, 10, 10, 60)[:1] + (60, 10, 10)
    assert m.clause_map(x, [0, 5]).shape == (2, 2, 10, 10)


# ------------------------------------------------------------------------ (de)serialising
def test_save_load_roundtrip(device):
    m = tt.SegmentationTsetlinMachine(
        3, 20, T=10, s=3.0, patch_size=3, position_encoding=4, weighted=True
    ).to(device)
    x = torch.randint(0, 2, (4, 2, 12, 12), device=device).bool()
    m.update(x, torch.randint(0, 3, (4, 12, 12), device=device))
    m.eval()
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    buf.seek(0)
    clone = tt.SegmentationTsetlinMachine(
        3, 20, T=10, s=3.0, patch_size=3, position_encoding=4, weighted=True,
        input_shape=(2, 12, 12),
    ).to(device)
    clone.load_state_dict(torch.load(buf, weights_only=True))
    clone.eval()
    assert torch.equal(clone.vote_map(x), m.vote_map(x))


# --------------------------------------------------------------------------------- metrics
def test_segmentation_metrics_basics():
    t = torch.tensor([[[0, 0, 1], [0, 1, 1], [2, 2, 1]]])
    p = t.clone()
    p[0, 0, 0] = 1
    assert tt.metrics.pixel_accuracy(p, t) == pytest.approx(8 / 9)
    ious = tt.metrics.iou(p, t, n_classes=3)
    assert ious[0] == pytest.approx(2 / 3)  # 2 of {0,0,0} kept, union 3
    assert ious[2] == pytest.approx(1.0)
    assert tt.metrics.mean_iou(p, t, n_classes=3) == pytest.approx(float(ious.mean()))
    d = tt.metrics.dice(p, t, n_classes=3)
    assert d[2] == pytest.approx(1.0)


def test_iou_is_nan_for_absent_classes():
    t = torch.zeros(1, 4, 4, dtype=torch.long)
    ious = tt.metrics.iou(t, t, n_classes=3)
    assert ious[0] == pytest.approx(1.0)
    assert torch.isnan(ious[1:]).all(), "absent classes must be NaN, not 0"
    assert tt.metrics.mean_iou(t, t, n_classes=3) == pytest.approx(1.0)


def test_metrics_ignore_index():
    t = torch.tensor([[[0, 1], [255, 255]]])
    p = torch.tensor([[[0, 1], [1, 1]]])
    assert tt.metrics.pixel_accuracy(p, t, ignore_index=255) == pytest.approx(1.0)
    assert tt.metrics.pixel_accuracy(p, t) < 1.0
    cm = tt.metrics.segmentation_confusion_matrix(p, t, n_classes=2, ignore_index=255)
    assert int(cm.sum()) == 2


def test_metrics_accept_vote_maps():
    votes = torch.randn(2, 4, 6, 6)
    target = torch.randint(0, 4, (2, 6, 6))
    assert tt.metrics.pixel_accuracy(votes, target) == pytest.approx(
        tt.metrics.pixel_accuracy(votes.argmax(1), target)
    )


def test_boundary_f1():
    def stripe(split):
        t = torch.zeros(1, 16, 16, dtype=torch.long)
        t[:, :, split:] = 1
        return t

    truth = stripe(8)
    assert tt.metrics.boundary_f1(truth, truth, tolerance=2) == pytest.approx(1.0)
    assert tt.metrics.boundary_f1(stripe(9), truth, tolerance=2) == pytest.approx(1.0)
    assert tt.metrics.boundary_f1(stripe(11), truth, tolerance=2) < 1.0
    # a prediction with no edge at all is a total miss, not an undefined score
    flat = torch.zeros(1, 16, 16, dtype=torch.long)
    assert tt.metrics.boundary_f1(flat, truth, tolerance=2) == 0.0


def test_boundary_f1_does_not_read_the_prediction_at_ignored_pixels():
    """GitHub #32: two predictions that differ only at an ignored pixel get the same score."""
    bf = tt.metrics.boundary_f1
    target = torch.tensor([[[0, 0, 1, 1, 255, 1, 1]]])
    a = torch.tensor([[[0, 0, 1, 0, 0, 1, 1]]])
    b = torch.tensor([[[0, 0, 1, 0, 1, 1, 1]]])
    # predicted boundary pixels 1, 2, 3; true ones 1, 2: precision 2/3, recall 1
    assert bf(a, target, tolerance=0, ignore_index=255) == pytest.approx(0.8)
    assert bf(b, target, tolerance=0, ignore_index=255) == pytest.approx(0.8)

    g = torch.Generator().manual_seed(0)
    for tol in (0, 1, 2):
        for _ in range(20):
            tgt = torch.randint(0, 3, (2, 12, 12), generator=g)
            hole = torch.rand(2, 12, 12, generator=g) < 0.2
            pred = torch.randint(0, 3, (2, 12, 12), generator=g)
            other = torch.where(hole, torch.randint(0, 3, (2, 12, 12), generator=g), pred)
            tgt = torch.where(hole, torch.full_like(tgt, 255), tgt)
            x, y = bf(pred, tgt, tolerance=tol, ignore_index=255), bf(other, tgt, tolerance=tol, ignore_index=255)
            assert x == pytest.approx(y, nan_ok=True)


def test_boundary_f1_ignored_pixels_make_no_boundary():
    bf = tt.metrics.boundary_f1
    # an ignored column between two classes: no pixel has a valid neighbour of another label
    tgt = torch.zeros(1, 6, 7, dtype=torch.long)
    tgt[:, :, 3] = 255
    tgt[:, :, 4:] = 1
    pred = torch.where(tgt == 255, torch.zeros_like(tgt), tgt)
    assert tt.metrics._boundary_mask(tgt, tgt != 255).sum() == 0
    assert tt.metrics._boundary_mask(pred, tgt != 255).sum() == 0
    assert bf(pred, tgt, tolerance=0, ignore_index=255) != bf(pred, tgt, tolerance=0, ignore_index=255)   # nan: no edge
    # a prediction that is wrong inside the valid region is still penalised
    wrong = pred.clone()
    wrong[:, :, 1] = 1
    assert bf(wrong, tgt, tolerance=0, ignore_index=255) == 0.0
    # no ignored pixel in the target: the argument changes nothing
    g = torch.Generator().manual_seed(1)
    t2, p2 = torch.randint(0, 3, (2, 10, 10), generator=g), torch.randint(0, 3, (2, 10, 10), generator=g)
    for tol in (0, 2):
        assert bf(p2, t2, tolerance=tol, ignore_index=255) == bf(p2, t2, tolerance=tol)
    # and without ignore_index the mask is the one of 0.8.2: a pixel with a 4-neighbour of another label
    lab = torch.tensor([[[0, 0, 1], [0, 2, 1]]])
    assert tt.metrics._boundary_mask(lab)[0, 0].tolist() == [[False, True, True], [True, True, True]]


def test_segmentation_report_renders():
    t = torch.randint(0, 3, (2, 8, 8))
    txt = tt.metrics.segmentation_report(t, t, class_names=["a", "b", "c"])
    assert "mean IoU" in txt and "pixel accuracy" in txt and "a" in txt


# --------------------------------------------------------------------------------- context
def test_boolean_pool():
    x = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    x[0, 0, 0, 0] = True
    x[0, 0, 2, 2] = x[0, 0, 2, 3] = True
    assert tt.functional.boolean_pool(x, 2).flatten().tolist() == [True, False, False, True]
    assert not tt.functional.boolean_pool(x, 2, "and").any()
    assert torch.equal(tt.functional.boolean_pool(x, 1), x)
    ones = torch.ones(1, 1, 2, 2, dtype=torch.bool)
    assert tt.functional.boolean_pool(ones, 2, "and").flatten().tolist() == [True]


def test_thermometer_cast_is_monotone():
    v = torch.tensor([[[[-30.0, 0.0], [10.0, 50.0]]]])
    out = tt.functional.thermometer_cast(v, (-20, 0, 20))
    assert out.shape == (1, 3, 2, 2)
    assert out[0, :, 0, 0].tolist() == [False, False, False]  # -30 clears nothing
    assert out[0, :, 1, 1].tolist() == [True, True, True]  # 50 clears everything
    assert out[0, :, 0, 1].tolist() == [True, True, False]  # 0 clears -20 and 0


def test_pyramid_encoder_shape_and_context():
    enc = tt.data.PyramidEncoder(scales=(1, 2, 4), patch=3)
    x = torch.rand(2, 3, 16, 16) > 0.5
    out = enc(x)
    assert out.shape == (2, enc.output_size(3), 16, 16)
    assert out.dtype == torch.bool
    # the full-resolution level's centre tap is the pixel itself
    centre = out[:, 4]  # plane 0, offset (0, 0) of a 3x3 patch
    assert torch.equal(centre, x[:, 0])


@pytest.mark.parametrize("patch", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("size", [(7, 7), (8, 6)])
def test_pyramid_encoder_any_patch_keeps_the_image_size(patch, size):
    """Issue #46: even patches crashed in the reshape (symmetric padding gave H + 1)."""
    H, W = size
    enc = tt.data.PyramidEncoder(scales=(1, 2), patch=patch)
    x = torch.rand(2, 3, H, W) > 0.5
    out = enc(x)
    assert out.shape == (2, enc.output_size(3), H, W)
    # full-resolution level against a direct reference: plane (z, i, j) is the input at
    # offset (i - a, j - a) with a = (patch - 1) // 2, zero outside the image
    a = (patch - 1) // 2
    xp = torch.zeros(2, 3, H + patch - 1, W + patch - 1, dtype=torch.bool)
    xp[:, :, a : a + H, a : a + W] = x
    ref = torch.stack(
        [xp[:, :, i : i + H, j : j + W] for i in range(patch) for j in range(patch)], dim=2
    ).flatten(1, 2)
    assert torch.equal(out[:, : 3 * patch * patch], ref)


def test_balanced_class_probabilities():
    y = torch.tensor([0] * 90 + [1] * 10)
    p = tt.data.balanced_class_probabilities(y, 2)
    assert p[1] == pytest.approx(1.0)
    assert p[0] == pytest.approx(10 / 90, abs=1e-6)
    p = tt.data.balanced_class_probabilities(y, 2, floor=0.5)
    assert p[0] == pytest.approx(0.5)


def test_patch_clause_outputs_is_the_unreduced_match_tensor(device):
    """The conv accessor must agree with the disjunction the model actually takes."""
    m = tt.ConvTsetlinMachine(2, 10, T=10, s=3.0, patch_size=3, input_shape=(1, 8, 8)).to(device)
    x = torch.randint(0, 2, (4, 1, 8, 8), device=device).bool()
    m.update(x, torch.randint(0, 2, (4,), device=device))
    m.eval()
    pm = m.patch_clause_outputs(x)
    assert pm.shape == (4, 6, 6, 20)
    assert torch.equal(pm.any(dim=1).any(dim=1), m.evaluate_clauses(x))


# ---------------------------------------------------------------------------------- data
def test_make_segmentation_shapes():
    x, y = make_segmentation_shapes(5, size=16, seed=0)
    assert x.shape == (5, 1, 16, 16) and x.dtype == torch.bool
    assert y.shape == (5, 16, 16) and y.dtype == torch.long
    assert set(y.unique().tolist()) <= {0, 1, 2}


def test_make_scenes():
    rgb, lab = make_scenes(4, 32, seed=0)
    assert rgb.shape == (4, 3, 32, 32) and 0.0 <= float(rgb.min()) and float(rgb.max()) <= 1.0
    assert lab.shape == (4, 32, 32)
    assert set(lab.unique().tolist()) <= set(range(len(tt.data.SCENE_CLASSES)))
    with pytest.raises(ValueError):
        make_scenes(1, 8)


# ------------------------------------------------------------------------------- trainer
def test_trainer_segmentation(device):
    x, y = make_segmentation_shapes(60, size=16, seed=0, device=device)
    m = tt.SegmentationTsetlinMachine(
        3, n_clauses=60, T=25, s=5.0, patch_size=5, weighted=True, n_states=100
    ).to(device)
    m.class_names = ["background", "disc", "ring"]
    trainer = tt.Trainer(m, device=device, batch_size=8, verbose=False)
    assert trainer.task == "segmentation"
    hist = trainer.fit((x, y), epochs=3, val_data=(x, y))
    assert "val_mean_iou" in hist.keys()
    assert "val_iou_disc" in hist.keys()
    assert 0.0 <= hist.epochs[-1]["batch_accuracy"] <= 1.0
    res = trainer.test((x, y))
    assert set(res) >= {"test_pixel_accuracy", "test_mean_iou", "test_mean_dice"}
    assert trainer.predict(x).shape == (60, 16, 16)


@pytest.mark.parametrize("start_training", [False, True])
def test_trainer_segmentation_keeps_the_model_mode(start_training):
    """Issue #41: the segmentation branches of evaluate / predict always ended in train()."""
    x, y = make_segmentation_shapes(8, size=12, seed=0)
    m = tt.SegmentationTsetlinMachine(3, n_clauses=20, T=10, s=5.0, patch_size=3, n_states=100)
    trainer = tt.Trainer(m, batch_size=4, verbose=False)
    trainer.fit((x, y), epochs=1)
    m.train(start_training)
    before = m(x)
    trainer.evaluate((x, y))
    assert m.training is start_training
    trainer.predict(x)
    assert m.training is start_training
    trainer.predict(x, return_votes=True)
    assert m.training is start_training
    assert torch.equal(m(x), before)


def test_trainer_segmentation_multilabel(device):
    x, y = make_segmentation_shapes(40, size=16, seed=0, device=device)
    masks = torch.stack([(y == 1), (y == 2)], dim=1)
    m = tt.CoalescedSegmentationTsetlinMachine(
        2, 100, T=25, s=5.0, patch_size=5, multi_label=True, n_states=100
    ).to(device)
    trainer = tt.Trainer(m, device=device, batch_size=8, verbose=False)
    res = trainer.evaluate((x, masks))
    assert set(res) == {"hamming_accuracy", "micro_f1"}


# ------------------------------------------------------------------------ interpretability
def test_explain_pixel(device):
    x, y = make_segmentation_shapes(40, size=16, seed=0, device=device)
    m = tt.SegmentationTsetlinMachine(
        3, 60, T=25, s=5.0, patch_size=5, weighted=True, n_states=100
    ).to(device)
    _train(m, x, y, epochs=5)
    e = tt.interpret.explain_pixel(m, x[0], 8, 8, target=int(y[0, 8, 8]))
    assert e.row == 8 and e.col == 8
    assert e.prediction == int(m.predict(x[:1])[0, 8, 8])
    assert len(e.votes) == 3
    if e.matched:
        # absolute naming puts real image coordinates in the rule
        assert "p[0," in e.matched[0].expression
    assert str(e).startswith("pixel (8, 8)")
    with pytest.raises(IndexError):
        tt.interpret.explain_pixel(m, x[0], 99, 0)


def test_explain_pixel_rejects_flat_models(device):
    m = tt.TsetlinMachine(8, 2, 10, T=10, s=3.0).to(device)
    with pytest.raises(TypeError):
        tt.interpret.explain_pixel(m, torch.zeros(8, device=device), 0, 0)


def test_clause_patch_and_region(device):
    m = tt.SegmentationTsetlinMachine(
        3, 20, T=10, s=3.0, patch_size=3, position_encoding=4, input_shape=(2, 16, 16)
    ).to(device)
    assert m.clause_patch(0).shape == (2, 3, 3)
    r = m.clause_region(0)
    assert r["y"] == (0, 15) and r["x"] == (0, 15)  # fresh clause constrains nothing
    names = m.pixel_feature_names(5, 7)
    assert names[0] == "p[0,4,6]"  # top-left of the 3x3 patch centred on (5, 7)
    assert len(names) == m.n_features


# ------------------------------------------------------------------------------ validation
def test_rejects_bad_arguments():
    with pytest.raises(ValueError, match="padding"):
        tt.SegmentationTsetlinMachine(3, 20, T=10, padding="valid")
    with pytest.raises(ValueError, match="patches_per_commit"):
        tt.SegmentationTsetlinMachine(3, 20, T=10, patches_per_commit=0)
    with pytest.raises(ValueError, match="position_encoding"):
        tt.SegmentationTsetlinMachine(3, 20, T=10, position_encoding=0)
    with pytest.raises(ValueError, match="multi-label"):
        tt.CoalescedSegmentationTsetlinMachine(
            3, 20, T=10, multi_label=True, ignore_index=255
        )


def test_rejects_bad_labels(device):
    m = tt.SegmentationTsetlinMachine(3, 20, T=10, s=3.0, patch_size=3).to(device)
    x = torch.randint(0, 2, (2, 1, 8, 8), device=device).bool()
    with pytest.raises(ValueError, match="labels must lie"):
        m.update(x, torch.full((2, 8, 8), 7, dtype=torch.long, device=device))
    with pytest.raises(ValueError, match="label maps"):
        m.update(x, torch.zeros(3, 8, 8, dtype=torch.long, device=device))


# ------------------------------------------------------------- target geometry (#36, #45)
_GEOMETRIES = [
    (3, 1, 1), (3, 2, 1), (5, 1, 2), (3, 1, 0), (3, 2, 0), (5, 2, 1), (1, 1, 0),
    ((3, 5), 1, (0, 1)), ((5, 3), (2, 1), (2, 0)), (2, 1, 0), (3, (1, 2), 0),
]


def _centre_labels_by_unfold(y_img, patch_size, stride, padding):
    """Label of the centre pixel each patch reads, from the encoder's own unfold geometry."""
    kh, kw = tt.models.conv._pair(patch_size)
    cols = torch.nn.functional.unfold(
        y_img.double()[None, None], kernel_size=(kh, kw), stride=stride, padding=padding
    )  # (1, kh*kw, P)
    return cols[0, (kh // 2) * kw + kw // 2].long()


@pytest.mark.parametrize("cls", ["single", "coalesced"])
@pytest.mark.parametrize("patch_size, stride, padding", _GEOMETRIES)
def test_full_resolution_targets_follow_the_patch_centres(cls, patch_size, stride, padding):
    H, W = 9, 11
    kw = dict(patch_size=patch_size, stride=stride, padding=padding, input_shape=(1, H, W))
    if cls == "single":
        m = tt.SegmentationTsetlinMachine(H * W, 2, T=2, **kw)
    else:
        m = tt.CoalescedSegmentationTsetlinMachine(H * W, 4, T=2, **kw)
    y = torch.arange(H * W).reshape(1, H, W)
    got = m._coerce_targets(y, 1, torch.device("cpu")).reshape(-1)
    assert torch.equal(got, _centre_labels_by_unfold(y[0], patch_size, stride, padding))


def test_valid_padding_samples_centres_not_corners():
    m = tt.SegmentationTsetlinMachine(25, 2, T=2, patch_size=3, padding=0, input_shape=(1, 5, 5))
    y = torch.arange(25).reshape(1, 5, 5)
    got = m._coerce_targets(y, 1, torch.device("cpu")).reshape(3, 3)
    assert torch.equal(got, y[0, 1:4, 1:4])


def test_multilabel_full_resolution_targets_follow_the_patch_centres():
    m = tt.CoalescedSegmentationTsetlinMachine(
        2, 4, T=2, multi_label=True, patch_size=3, padding=0, input_shape=(1, 5, 5))
    y = torch.zeros(1, 2, 5, 5, dtype=torch.bool)
    y[0, 0, 1, 1] = True  # centre of patch (0, 0)
    y[0, 1, 0, 0] = True  # a corner: no patch is centred there
    got = m._coerce_targets(y, 1, torch.device("cpu"))  # (1, P, K)
    assert got.shape == (1, 9, 2)
    assert bool(got[0, 0, 0]) and int(got[..., 0].sum()) == 1
    assert int(got[..., 1].sum()) == 0
    with pytest.raises(ValueError, match="label map"):
        m._coerce_targets(torch.zeros(1, 2, 4, 4, dtype=torch.bool), 1, torch.device("cpu"))


def test_output_grid_targets_are_unchanged():
    m = tt.SegmentationTsetlinMachine(9, 2, T=2, patch_size=3, padding=0, input_shape=(1, 5, 5))
    y = torch.arange(9).reshape(1, 3, 3)
    assert torch.equal(m._coerce_targets(y, 1, torch.device("cpu")), y.reshape(1, 9))


def test_centres_outside_the_image_are_rejected(device):
    m = tt.SegmentationTsetlinMachine(2, 4, T=2, patch_size=3, padding=2, input_shape=(1, 9, 9)).to(device)
    x = torch.zeros(1, 1, 9, 9, dtype=torch.bool, device=device)
    with pytest.raises(ValueError, match="outside"):
        m.update(x, torch.zeros(1, 9, 9, dtype=torch.long, device=device))
    assert m.output_shape() == (11, 11)
    m.update(x, torch.zeros(1, 11, 11, dtype=torch.long, device=device))  # output grid works


@pytest.mark.parametrize("patch_size", [2, 4, (2, 3), (3, 2)])
@pytest.mark.parametrize("cls", [tt.SegmentationTsetlinMachine, tt.CoalescedSegmentationTsetlinMachine])
def test_same_padding_rejects_even_kernels(cls, patch_size):
    with pytest.raises(ValueError, match="odd patch_size"):
        cls(2, 4, T=2, patch_size=patch_size, input_shape=(1, 4, 4))
    m = cls(2, 4, T=2, patch_size=patch_size, padding=0, input_shape=(1, 4, 4))  # explicit is fine
    assert m.output_shape()[0] <= 4


# ------------------------------------------------------------------ position names (#44)
def _parse_bound(name):
    axis, t = name.split(">")
    return axis, int(t)


@pytest.mark.parametrize("bits, shape", [(2, (1, 10, 10)), (2, (1, 8, 8)), (3, (1, 7, 12)), (True, (1, 6, 9))])
def test_position_names_match_the_encoded_bits(bits, shape):
    m = tt.SegmentationTsetlinMachine(2, 2, T=2, patch_size=1, position_encoding=bits, input_shape=shape)
    Py, Px = m.output_shape()
    table = m._position_bits_table(Py, Px, torch.device("cpu"))
    names = m.default_feature_names()[1:]
    assert m.pixel_feature_names(0, 0)[1:] == names
    assert len(names) == table.shape[1]
    ys = torch.arange(Py).repeat_interleave(Px)
    xs = torch.arange(Px).repeat(Py)
    for k, name in enumerate(names):
        axis, t = _parse_bound(name)
        coord = ys if axis == "y" else xs
        assert torch.equal(table[:, k], coord > t), name


@pytest.mark.parametrize("bits", [2, 3, True])
def test_printed_position_rules_agree_with_clause_region(bits):
    m = tt.SegmentationTsetlinMachine(2, 2, T=2, patch_size=1, position_encoding=bits, input_shape=(1, 10, 8))
    Fn = int(m.n_features)
    names = m.default_feature_names()
    Py, Px = m.output_shape()
    for k in range(1, Fn):
        axis, t = _parse_bound(names[k])
        n_pos = Py if axis == "y" else Px
        for negated in (False, True):
            m.ta_state.zero_()
            m.ta_state[0, k + (Fn if negated else 0)] = m.n_states
            m._refresh_include()
            expected = (0, t) if negated else (t + 1, n_pos - 1)
            assert m.clause_region(0)[axis] == expected, (names[k], negated)
    m.ta_state.zero_()
    m.ta_state[0, 1] = m.n_states
    m._refresh_include()
    assert names[1] in m.clause_expression(0)


def test_full_resolution_position_names_are_unchanged():
    m = tt.SegmentationTsetlinMachine(2, 2, T=2, patch_size=1, position_encoding=True, input_shape=(1, 4, 3))
    assert m.default_feature_names()[1:] == ["y>0", "y>1", "y>2", "x>0", "x>1"]
