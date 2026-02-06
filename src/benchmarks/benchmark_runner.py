"""
Benchmark Runner Module

Provides utilities for running comprehensive benchmarks on models
across different hardware configurations and pruning levels.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import time
import json
import yaml
from datetime import datetime
from tqdm import tqdm
import numpy as np

from src.core.models import get_model, get_model_info
from src.core.evaluators import (
    AccuracyEvaluator,
    LatencyEvaluator,
    ThroughputEvaluator,
    HardwareResourceEvaluator,
)
from src.core.hardware_profiles import HardwareProfile, HardwareProfiler


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark runs"""
    model_name: str
    num_classes: int = 1000
    pretrained: bool = True
    
    # Dataset settings
    dataset_name: str = "imagenet"
    batch_size: int = 32
    num_workers: int = 4
    
    # Hardware settings
    target_profile_name: str = "gpu_nvidia_t4"
    device: str = "auto"
    
    # Benchmark settings
    warmup_iterations: int = 10
    latency_measure_iterations: int = 100
    throughput_measure_time: float = 5.0
    
    # Output settings
    output_dir: str = "./results"
    save_detailed_results: bool = True


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run"""
    timestamp: str
    config: Dict[str, Any]
    model_name: str
    total_parameters: int
    estimated_flops: int
    
    top1_accuracy: float = 0.0
    top5_accuracy: float = 0.0
    latency_mean: float = 0.0
    latency_std: float = 0.0
    latency_p95: float = 0.0
    latency_p99: float = 0.0
    throughput_samples_per_sec: float = 0.0
    hardware_profile: Dict[str, Any] = field(default_factory=dict)
    resource_utilization: Dict[str, float] = field(default_factory=dict)
    efficiency_score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "config": self.config,
            "model": {"name": self.model_name, "total_parameters": self.total_parameters, "estimated_flops": self.estimated_flops},
            "accuracy": {"top1": self.top1_accuracy, "top5": self.top5_accuracy},
            "latency_ms": {"mean": self.latency_mean, "std": self.latency_std, "p95": self.latency_p95, "p99": self.latency_p99},
            "throughput_samples_per_sec": self.throughput_samples_per_sec,
            "hardware": self.hardware_profile,
            "efficiency_score": self.efficiency_score,
        }


class BenchmarkRunner:
    """Comprehensive benchmark runner for model evaluation."""
    
    def __init__(self, config: Optional[BenchmarkConfig] = None):
        self.config = config or BenchmarkConfig(model_name="resnet50")
        self.device = self._get_device()
        self.results: List[BenchmarkResult] = []
        
    def _get_device(self) -> torch.device:
        if self.config.device == "cuda":
            return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def _load_model(self) -> nn.Module:
        model = get_model(name=self.config.model_name, num_classes=self.config.num_classes, pretrained=self.config.pretrained)
        model = model.to(self.device)
        model.eval()
        return model
    
    def _get_hardware_profile(self) -> Dict[str, Any]:
        if self.device.type == "cuda":
            profile = HardwareProfiler.detect_gpu()
        else:
            profile = HardwareProfiler.detect_cpu()
        return profile.to_dict() if profile else {"name": "Unknown", "type": self.device.type}
    
    def run(self, dataloader=None, input_shape=(1, 3, 224, 224)) -> BenchmarkResult:
        print(f"Loading model: {self.config.model_name}")
        model = self._load_model()
        model_info = get_model_info(model)
        
        print("Running benchmarks...")
        results = {}
        
        if dataloader is not None:
            print("  - Accuracy benchmark...")
            evaluator = AccuracyEvaluator(top_k=(1, 5))
            acc_results = evaluator.evaluate(model, dataloader, self.device)
            results["top1_accuracy"] = acc_results["accuracy"]["top_1"]
            results["top5_accuracy"] = acc_results["accuracy"]["top_5"]
        else:
            results["top1_accuracy"] = 0.0
            results["top5_accuracy"] = 0.0
        
        print("  - Latency benchmark...")
        lat_evaluator = LatencyEvaluator(warmup_iterations=self.config.warmup_iterations, measurement_iterations=self.config.latency_measure_iterations)
        lat_results = lat_evaluator.evaluate(model, input_shape, self.device)
        
        print("  - Throughput benchmark...")
        thru_evaluator = ThroughputEvaluator(warmup_iterations=self.config.warmup_iterations, measurement_time=self.config.throughput_measure_time)
        thru_results = thru_evaluator.evaluate(model, input_shape, self.device)
        
        hardware_profile = self._get_hardware_profile()
        
        efficiency = results["top1_accuracy"] / lat_results["latency_mean_ms"] if results["top1_accuracy"] > 0 and lat_results["latency_mean_ms"] > 0 else 0
        
        result = BenchmarkResult(
            timestamp=datetime.now().isoformat(),
            config=self.config.__dict__,
            model_name=self.config.model_name,
            total_parameters=model_info["total_parameters"],
            estimated_flops=model_info["estimated_flops"],
            top1_accuracy=results.get("top1_accuracy", 0.0),
            top5_accuracy=results.get("top5_accuracy", 0.0),
            latency_mean=lat_results["latency_mean_ms"],
            latency_std=lat_results["latency_std_ms"],
            latency_p95=lat_results["latency_p95_ms"],
            latency_p99=lat_results["latency_p99_ms"],
            throughput_samples_per_sec=thru_results["throughput_samples_per_sec"],
            hardware_profile=hardware_profile,
            efficiency_score=efficiency,
        )
        
        self.results.append(result)
        return result
    
    def save_results(self, filename=None) -> str:
        if not filename:
            filename = f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        filepath = output_dir / filename
        
        results_dict = {"timestamp": datetime.now().isoformat(), "config": self.config.__dict__, "results": [r.to_dict() for r in self.results]}
        with open(filepath, 'w') as f:
            json.dump(results_dict, f, indent=2)
        print(f"Results saved to: {filepath}")
        return str(filepath)


def run_benchmark(model_name, dataloader=None, **kwargs) -> BenchmarkResult:
    config = BenchmarkConfig(model_name=model_name, **kwargs)
    runner = BenchmarkRunner(config)
    return runner.run(dataloader)

