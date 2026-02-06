"""
HAPIES v4 - Hardware-Aware Pruning and Inference Optimization System

A comprehensive framework for hardware-aware model optimization,
featuring pruning, hardware profiling, and performance evaluation.
"""

__version__ = "4.0.0"
__author__ = "KiboTheNeko"

from .core import (
    hardware_profiles,
    pruners,
    models,
    evaluators,
)
from .benchmarks import (
    benchmark_runner,
    dataset_manager,
)
from .utils import (
    visualization,
    metrics,
)

__all__ = [
    "__version__",
    "hardware_profiles",
    "pruners",
    "models",
    "evaluators",
    "benchmark_runner",
    "dataset_manager",
    "visualization",
    "metrics",
]

