"""Tsetlin machine model zoo."""

from .base import FeedbackAccumulator, TsetlinMachineBase
from .classifier import TsetlinMachine
from .coalesced import CoalescedTsetlinMachine
from .conv import (
    Conv1dTsetlinMachine,
    Conv3dCoalescedTsetlinMachine,
    Conv3dRegressionTsetlinMachine,
    Conv3dTsetlinMachine,
    ConvCoalescedTsetlinMachine,
    ConvRegressionTsetlinMachine,
    ConvTsetlinMachine,
)
from .fuzzy import FuzzyTsetlinMachine
from .graph import GraphTsetlinMachine
from .regression import RegressionTsetlinMachine
from .segmentation import (
    CoalescedSegmentationTsetlinMachine,
    SegmentationTsetlinMachine,
)

__all__ = [
    "TsetlinMachineBase",
    "FeedbackAccumulator",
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
]
