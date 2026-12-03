"""Phase v085 (v085.py): data preparation and the 0.8.5 behaviours the phase relies on."""
import importlib.util
from pathlib import Path

import torch

import torchtsetlin as tt

_spec = importlib.util.spec_from_file_location("v085", Path(__file__).resolve().parents[1] / "v085.py")
v085 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v085)


def test_augmentation_moves_planes_and_mask_together():
    x = torch.zeros(1, 2, 8, 8, dtype=torch.bool)
    y = torch.zeros(1, 8, 8, dtype=torch.long)
    x[0, :, 1, 6] = True
    y[0, 1, 6] = 1
    ds = v085.TrainSet(x, y, aug=True, seed=0)
    seen = set()
    for _ in range(40):
        xa, ya = ds[0]
        assert torch.equal(xa[0], ya.bool()) and torch.equal(xa[1], ya.bool())
        seen.add(tuple(torch.nonzero(ya)[0].tolist()))
    assert len(seen) > 1  # draws differ between accesses


def test_boundary_band_marks_both_sides_of_an_edge():
    y = torch.zeros(1, 6, 6, dtype=torch.long)
    y[0, :, 3:] = 1
    band = v085.boundary_band(y, 1)
    assert band[0, :, 2:4].all() and not band[0, :, :2].any() and not band[0, :, 4:].any()


def test_boolean_split_reads_every_sample_once():
    d = {"split": {"train": torch.arange(3)}, "x": torch.randint(0, 256, (3, 3, 4, 4), dtype=torch.uint8),
         "y": torch.randint(0, 2, (3, 4, 4), dtype=torch.uint8)}
    x, y = v085.boolean_split(d, "train")
    assert x.shape == (3, 12, 4, 4) and x.dtype == torch.bool and torch.equal(y, d["y"].long())


def test_custom_metrics_skip_the_band_and_names_match_the_encoder():
    m = tt.SegmentationTsetlinMachine(2, 4, T=2, patch_size=1, position_encoding=8, input_shape=(1, 6, 64),
                                      ignore_index=v085.IGNORE)
    t = tt.Trainer(m, verbose=False, metrics={"polyp_iou": v085.polyp_iou})
    y = torch.zeros(1, 6, 64, dtype=torch.long)
    y[0, :3] = v085.IGNORE
    out = t.evaluate((torch.zeros(1, 1, 6, 64, dtype=torch.bool), y))
    assert "polyp_iou" in out  # model predicts background everywhere: no polyp pixel -> nan, not an index error
    assert [n for n in m.default_feature_names() if n.startswith("x>")] == [f"x>{k}" for k in (7, 14, 21, 28, 35, 42, 49, 56)]
