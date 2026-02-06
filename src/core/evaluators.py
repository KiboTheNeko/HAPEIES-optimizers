"""
Evaluators Module

Provides performance evaluation utilities for pruned and optimized models.
Includes accuracy, latency, throughput, and hardware-aware metrics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Any, Tuple, Callable
from abc import ABC, abstractmethod
import time
import numpy as np
from collections import defaultdict
import psutil
import GPUtil


class BaseEvaluator(ABC):
    """Abstract base class for evaluators"""
    
    @abstractmethod
    def evaluate(self, model: nn.Module, dataloader: torch.utils.data.DataLoader) -> Dict[str, Any]:
        """Run evaluation"""
        pass


class AccuracyEvaluator(BaseEvaluator):
    """Evaluator for classification accuracy"""
    
    def __init__(self, top_k: Tuple[int] = (1, 5)):
        """
        Initialize accuracy evaluator.
        
        Args:
            top_k: K values for top-k accuracy
        """
        self.top_k = top_k
        
    def evaluate(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        Calculate accuracy metrics.
        
        Args:
            model: Model to evaluate
            dataloader: DataLoader for evaluation
            device: Device to run on
            
        Returns:
            Dictionary with accuracy metrics
        """
        model.eval()
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        
        correct = {f"top_{k}": 0 for k in self.top_k}
        total = 0
        
        with torch.no_grad():
            for images, labels in dataloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                
                for k in self.top_k:
                    if k == 1:
                        _, predicted = outputs.max(1)
                        correct["top_1"] += predicted.eq(labels).sum().item()
                    else:
                        _, predicted = outputs.topk(k, 1, True, True)
                        correct[f"top_{k}"] += predicted.eq(labels.view(-1, 1)).sum().item()
                
                total += labels.size(0)
        
        accuracy = {k: 100.0 * correct[f"top_{k}"] / total for k in self.top_k}
        
        return {
            "accuracy": accuracy,
            "correct_predictions": correct,
            "total_samples": total,
        }


class LatencyEvaluator(BaseEvaluator):
    """Evaluator for inference latency"""
    
    def __init__(
        self,
        warmup_iterations: int = 10,
        measurement_iterations: int = 100,
        batch_size: int = 1,
    ):
        """
        Initialize latency evaluator.
        
        Args:
            warmup_iterations: Number of warmup iterations
            measurement_iterations: Number of iterations for measurement
            batch_size: Batch size for benchmarking
        """
        self.warmup_iterations = warmup_iterations
        self.measurement_iterations = measurement_iterations
        self.batch_size = batch_size
        
    def evaluate(
        self,
        model: nn.Module,
        input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        Measure inference latency.
        
        Args:
            model: Model to evaluate
            input_shape: Input tensor shape
            device: Device to run on
            
        Returns:
            Dictionary with latency metrics
        """
        model.eval()
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        
        dummy_input = torch.randn(input_shape).to(device)
        
        # Warmup
        for _ in range(self.warmup_iterations):
            _ = model(dummy_input)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Measure latency
        times = []
        for _ in range(self.measurement_iterations):
            start_time = time.perf_counter()
            _ = model(dummy_input)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start_time)
        
        times = np.array(times) * 1000  # Convert to ms
        
        return {
            "latency_mean_ms": float(np.mean(times)),
            "latency_std_ms": float(np.std(times)),
            "latency_min_ms": float(np.min(times)),
            "latency_max_ms": float(np.max(times)),
            "latency_p50_ms": float(np.percentile(times, 50)),
            "latency_p95_ms": float(np.percentile(times, 95)),
            "latency_p99_ms": float(np.percentile(times, 99)),
        }


class ThroughputEvaluator(BaseEvaluator):
    """Evaluator for inference throughput"""
    
    def __init__(
        self,
        warmup_iterations: int = 10,
        measurement_time: float = 5.0,  # seconds
        batch_size: int = 1,
    ):
        """
        Initialize throughput evaluator.
        
        Args:
            warmup_iterations: Number of warmup iterations
            measurement_time: Time to measure throughput (seconds)
            batch_size: Batch size for benchmarking
        """
        self.warmup_iterations = warmup_iterations
        self.measurement_time = measurement_time
        self.batch_size = batch_size
        
    def evaluate(
        self,
        model: nn.Module,
        input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        Measure inference throughput.
        
        Args:
            model: Model to evaluate
            input_shape: Input tensor shape
            device: Device to run on
            
        Returns:
            Dictionary with throughput metrics
        """
        model.eval()
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        
        dummy_input = torch.randn(input_shape).to(device)
        
        # Warmup
        for _ in range(self.warmup_iterations):
            _ = model(dummy_input)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Measure throughput
        start_time = time.perf_counter()
        samples_processed = 0
        
        while time.perf_counter() - start_time < self.measurement_time:
            for _ in range(10):  # Process in batches
                _ = model(dummy_input)
                samples_processed += 1
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        elapsed_time = time.perf_counter() - start_time
        throughput = samples_processed / elapsed_time
        
        return {
            "throughput_samples_per_sec": float(throughput),
            "throughput_images_per_sec": float(throughput * self.batch_size),
            "samples_processed": samples_processed,
            "measurement_time_sec": elapsed_time,
        }


class HardwareResourceEvaluator(BaseEvaluator):
    """Evaluator for hardware resource utilization"""
    
    def evaluate(
        self,
        model: nn.Module,
        dataloader: Optional[torch.utils.data.DataLoader] = None,
    ) -> Dict[str, Any]:
        """
        Measure hardware resource utilization.
        
        Args:
            model: Model being evaluated
            dataloader: Optional dataloader for sustained load
            
        Returns:
            Dictionary with resource utilization metrics
        """
        resources = {}
        
        # CPU utilization
        resources["cpu_percent"] = psutil.cpu_percent()
        resources["cpu_memory_percent"] = psutil.virtual_memory().percent
        
        # GPU utilization (if available)
        if torch.cuda.is_available():
            resources["gpu_memory_used_mb"] = torch.cuda.memory_allocated() / (1024**2)
            resources["gpu_memory_reserved_mb"] = torch.cuda.memory_reserved() / (1024**2)
            resources["gpu_memory_percent"] = (
                torch.cuda.memory_allocated() / torch.cuda.get_device_properties(0).total_memory * 100
            )
            
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    resources["gpu_utilization_percent"] = gpus[0].load * 100
                    resources["gpu_temperature_c"] = gpus[0].temperature
            except:
                resources["gpu_utilization_percent"] = 0
                resources["gpu_temperature_c"] = 0
        else:
            resources["gpu_memory_used_mb"] = 0
            resources["gpu_memory_reserved_mb"] = 0
            resources["gpu_utilization_percent"] = 0
        
        return resources


class ComprehensiveEvaluator(BaseEvaluator):
    """
    Comprehensive evaluator that combines multiple evaluation aspects.
    """
    
    def __init__(
        self,
        accuracy_top_k: Tuple[int] = (1, 5),
        latency_warmup: int = 10,
        latency_measure: int = 100,
        throughput_time: float = 5.0,
    ):
        self.accuracy_evaluator = AccuracyEvaluator(top_k=accuracy_top_k)
        self.latency_evaluator = LatencyEvaluator(
            warmup_iterations=latency_warmup,
            measurement_iterations=latency_measure,
        )
        self.throughput_evaluator = ThroughputEvaluator(
            warmup_iterations=latency_warmup,
            measurement_time=throughput_time,
        )
        self.resource_evaluator = HardwareResourceEvaluator()
        
    def evaluate(
        self,
        model: nn.Module,
        dataloader: Optional[torch.utils.data.DataLoader] = None,
        input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        Run comprehensive evaluation.
        
        Args:
            model: Model to evaluate
            dataloader: DataLoader for accuracy evaluation
            input_shape: Input tensor shape for latency/throughput
            device: Device to run on
            
        Returns:
            Dictionary with all evaluation metrics
        """
        results = {}
        
        # Accuracy
        if dataloader is not None:
            accuracy_results = self.accuracy_evaluator.evaluate(
                model, dataloader, device
            )
            results.update(accuracy_results)
        
        # Latency
        latency_results = self.latency_evaluator.evaluate(model, input_shape, device)
        results.update(latency_results)
        
        # Throughput
        throughput_results = self.throughput_evaluator.evaluate(model, input_shape, device)
        results.update(throughput_results)
        
        # Hardware resources
        resource_results = self.resource_evaluator.evaluate(model, dataloader)
        results.update(resource_results)
        
        # Calculate efficiency score
        if "latency_mean_ms" in results and "accuracy" in results:
            top1_acc = results["accuracy"].get("top_1", 0)
            latency = results["latency_mean_ms"]
            results["efficiency_score"] = top1_acc / latency if latency > 0 else 0
        
        return results


def evaluate_model(
    model: nn.Module,
    dataloader: Optional[torch.utils.data.DataLoader] = None,
    input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
    device: Optional[torch.device] = None,
    metrics: List[str] = ["accuracy", "latency", "throughput"],
) -> Dict[str, Any]:
    """
    Convenience function for model evaluation.
    
    Args:
        model: Model to evaluate
        dataloader: DataLoader for accuracy evaluation
        input_shape: Input tensor shape
        device: Device to run on
        metrics: List of metrics to compute
        
    Returns:
        Dictionary with evaluation metrics
    """
    evaluator = ComprehensiveEvaluator()
    return evaluator.evaluate(model, dataloader, input_shape, device)


def compare_models(
    baseline_results: Dict[str, Any],
    optimized_results: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare baseline and optimized model results.
    
    Args:
        baseline_results: Results from original model
        optimized_results: Results from optimized model
        
    Returns:
        Dictionary with comparison metrics
    """
    comparison = {}
    
    # Accuracy comparison
    if "accuracy" in baseline_results and "accuracy" in optimized_results:
        comparison["accuracy_delta"] = {
            k: optimized_results["accuracy"].get(k, 0) - baseline_results["accuracy"].get(k, 0)
            for k in baseline_results["accuracy"].keys()
        }
    
    # Latency comparison
    if "latency_mean_ms" in baseline_results and "latency_mean_ms" in optimized_results:
        baseline_latency = baseline_results["latency_mean_ms"]
        optimized_latency = optimized_results["latency_mean_ms"]
        comparison["latency_speedup"] = baseline_latency / optimized_latency
        comparison["latency_improvement_percent"] = (
            (baseline_latency - optimized_latency) / baseline_latency * 100
        )
    
    # Throughput comparison
    if "throughput_samples_per_sec" in baseline_results and "throughput_samples_per_sec" in optimized_results:
        comparison["throughput_speedup"] = (
            optimized_results["throughput_samples_per_sec"] /
            baseline_results["throughput_samples_per_sec"]
        )
    
    # Resource comparison
    for resource in ["gpu_memory_used_mb", "cpu_percent"]:
        if resource in baseline_results and resource in optimized_results:
            comparison[f"{resource}_reduction_percent"] = (
                (baseline_results[resource] - optimized_results[resource]) /
                baseline_results[resource] * 100
                if baseline_results[resource] > 0 else 0
            )
    
    return comparison

