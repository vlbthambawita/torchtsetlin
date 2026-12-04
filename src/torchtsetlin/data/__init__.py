"""Data preparation: Booleanization encoders, splits and dataset wrappers.

The datasets themselves are in :mod:`torchtsetlin.datasets`; the generators and loaders that
used to live here (``make_noisy_xor``, ``load_mnist_boolean``, ...) remain importable from
this module.
"""

from .datasets import (
    SCENE_CLASSES,
    BooleanTensorDataset,
    TransformDataset,
    balanced_class_probabilities,
    load_mnist_boolean,
    load_segmentation_boolean,
    load_torchvision_boolean,
    load_voc_segmentation_boolean,
    make_2d_noisy_xor,
    make_3d_shapes,
    make_noisy_xor,
    make_parity,
    make_scenes,
    make_segmentation_shapes,
    make_shapes,
    make_xor,
    to_boolean_tensors,
)
from .encoders import (
    AdaptiveThresholdEncoder,
    Binarizer,
    BitPlaneEncoder,
    BooleanEncoder,
    ColorThermometerEncoder,
    Compose,
    Flatten,
    HypervectorEncoder,
    OneHotEncoder,
    PyramidEncoder,
    QuantileOneHotEncoder,
    ThermometerEncoder,
    thermometer_thresholds,
)
from .graphs import GraphBatch, SymbolTable
from .splits import random_oversample, stratified_split

__all__ = [
    "random_oversample",
    "stratified_split",
    "QuantileOneHotEncoder",
    "SCENE_CLASSES",
    "BooleanTensorDataset",
    "TransformDataset",
    "GraphBatch",
    "SymbolTable",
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
    "balanced_class_probabilities",
    "to_boolean_tensors",
    "AdaptiveThresholdEncoder",
    "Binarizer",
    "BitPlaneEncoder",
    "BooleanEncoder",
    "ColorThermometerEncoder",
    "Compose",
    "Flatten",
    "HypervectorEncoder",
    "OneHotEncoder",
    "PyramidEncoder",
    "ThermometerEncoder",
    "thermometer_thresholds",
]
