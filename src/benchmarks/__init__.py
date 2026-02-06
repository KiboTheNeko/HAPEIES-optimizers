"""Benchmarks module initialization"""
from .benchmark_runner import BenchmarkRunner, run_benchmark
from .dataset_manager import DatasetManager, get_dataset

__all__ = ["BenchmarkRunner", "run_benchmark", "DatasetManager", "get_dataset"]

