"""Datasets: downloadable benchmarks, torchvision loaders and generated data.

* **Benchmarks that download on first use** (torchvision style): :class:`HIGGS`,
  :class:`Electricity`, :class:`MagicTelescope`, :class:`PhishingWebsites`,
  :class:`BayesianNetworkDataset`, :class:`IMDB`, :class:`Reuters`,
  :class:`BooleanImageDataset`.
* **Loaders** that booleanize torchvision datasets into tensors: ``load_mnist_boolean``,
  ``load_torchvision_boolean``, ``load_segmentation_boolean``, ``load_voc_segmentation_boolean``.
* **Generators**: ``make_noisy_xor``, ``make_shapes``, ``make_scenes``, ...

Encoders, splits and dataset wrappers are in :mod:`torchtsetlin.data`.
"""

from .benchmarks import (
    HIGGS,
    IMDB,
    BayesianNetworkDataset,
    BooleanImageDataset,
    Electricity,
    MagicTelescope,
    PhishingWebsites,
    Reuters,
)
from .loaders import (
    load_mnist_boolean,
    load_segmentation_boolean,
    load_torchvision_boolean,
    load_voc_segmentation_boolean,
)
from .synthetic import (
    SCENE_CLASSES,
    make_2d_noisy_xor,
    make_3d_shapes,
    make_noisy_xor,
    make_parity,
    make_scenes,
    make_segmentation_shapes,
    make_shapes,
    make_xor,
)

__all__ = [
    "HIGGS",
    "IMDB",
    "BayesianNetworkDataset",
    "BooleanImageDataset",
    "Electricity",
    "MagicTelescope",
    "PhishingWebsites",
    "Reuters",
    "SCENE_CLASSES",
    "load_mnist_boolean",
    "load_segmentation_boolean",
    "load_torchvision_boolean",
    "load_voc_segmentation_boolean",
    "make_2d_noisy_xor",
    "make_3d_shapes",
    "make_noisy_xor",
    "make_parity",
    "make_scenes",
    "make_segmentation_shapes",
    "make_shapes",
    "make_xor",
]
