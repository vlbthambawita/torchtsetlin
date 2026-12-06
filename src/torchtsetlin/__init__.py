"""torchtsetlin: Fast, Interpretable Tsetlin Machines for PyTorch.

Quick start::

    import torchtsetlin as tt

    model = tt.TsetlinMachine(n_features=12, n_classes=2, n_clauses=20, T=15, s=3.9).to("cuda")
    for x, y in loader:                 # Boolean features, integer labels
        model.update(x.cuda(), y.cuda())  # learn (Type I / Type II feedback)
    pred = model.predict(x_test.cuda())  # argmax of the vote sums
"""

from . import data, datasets, functional, interpret, metrics, viz
from .models import (
    CoalescedSegmentationTsetlinMachine,
    CoalescedTsetlinMachine,
    Conv1dTsetlinMachine,
    Conv3dCoalescedTsetlinMachine,
    Conv3dRegressionTsetlinMachine,
    Conv3dTsetlinMachine,
    ConvCoalescedTsetlinMachine,
    ConvRegressionTsetlinMachine,
    ConvTsetlinMachine,
    FuzzyTsetlinMachine,
    GraphTsetlinMachine,
    RegressionTsetlinMachine,
    SegmentationTsetlinMachine,
    TsetlinMachine,
    TsetlinMachineBase,
)
from .train import (
    Callback,
    CSVLogger,
    EarlyStopping,
    History,
    HyperparameterSchedule,
    LambdaCallback,
    ModelCheckpoint,
    ProgressLogger,
    StateSummaryLogger,
    Trainer,
    evaluate,
    predict,
)
from .utils import seed_everything

__version__ = "0.10.0"
__all__ = [
    "__version__",
    # sub-packages
    "data",
    "datasets",
    "functional",
    "interpret",
    "metrics",
    "viz",
    # models
    "TsetlinMachineBase",
    "TsetlinMachine",
    "FuzzyTsetlinMachine",
    "CoalescedTsetlinMachine",
    "RegressionTsetlinMachine",
    "ConvTsetlinMachine",
    "ConvCoalescedTsetlinMachine",
    "ConvRegressionTsetlinMachine",
    "Conv1dTsetlinMachine",
    "Conv3dTsetlinMachine",
    "Conv3dCoalescedTsetlinMachine",
    "Conv3dRegressionTsetlinMachine",
    "SegmentationTsetlinMachine",
    "CoalescedSegmentationTsetlinMachine",
    "GraphTsetlinMachine",
    # training
    "Trainer",
    "evaluate",
    "predict",
    "History",
    "Callback",
    "EarlyStopping",
    "ModelCheckpoint",
    "CSVLogger",
    "LambdaCallback",
    "HyperparameterSchedule",
    "ProgressLogger",
    "StateSummaryLogger",
    # utils
    "seed_everything",
]
