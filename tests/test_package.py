"""Packaging sanity checks (guards against subpackages missing from the wheel)."""

import importlib
import pkgutil

import torchtsetlin


def test_all_subpackages_present():
    found = {m.name for m in pkgutil.iter_modules(torchtsetlin.__path__)}
    assert {"data", "datasets", "models", "train", "functional", "metrics", "interpret", "viz", "utils"} <= found


def test_version_matches_metadata():
    from importlib.metadata import version

    assert torchtsetlin.__version__ == version("torchtsetlin")


def test_public_names_importable():
    for name in torchtsetlin.__all__:
        assert getattr(torchtsetlin, name, None) is not None, name
    for mod in ("torchtsetlin.data", "torchtsetlin.datasets", "torchtsetlin.train", "torchtsetlin.models"):
        importlib.import_module(mod)


def test_datasets_moved_out_of_data_keep_their_old_names():
    """Generators and loaders live in ``torchtsetlin.datasets`` since 0.9; the names they had
    in ``torchtsetlin.data`` (and ``torchtsetlin.data.datasets``) are the same objects."""
    import torchtsetlin.data.datasets as old_module
    from torchtsetlin import data, datasets

    moved = [n for n in datasets.__all__ if n.startswith(("make_", "load_")) or n == "SCENE_CLASSES"]
    assert len(moved) == 13
    for name in moved:
        assert getattr(data, name) is getattr(datasets, name), name
        assert getattr(old_module, name) is getattr(datasets, name), name
    # the downloadable benchmarks were never released under torchtsetlin.data
    assert not hasattr(data, "HIGGS") and hasattr(datasets, "HIGGS")
    for name in data.__all__ + datasets.__all__:
        assert getattr(data, name, None) is not None or getattr(datasets, name, None) is not None, name
