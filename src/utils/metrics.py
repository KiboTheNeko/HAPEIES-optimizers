"""
Metrics Module

Provides comprehensive performance metrics for model evaluation.
Includes accuracy, efficiency, and compression metrics.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict
import math


class MetricsCalculator:
    """Calculator for various performance metrics"""
    
    @staticmethod
    def accuracy(output: torch.Tensor, target: torch.Tensor, top_k: Tuple[int] = (1, 5)) -> Dict[str, float]:
        """
        Calculate top-k accuracy.
        
        Args:
            output: Model predictions (batch, num_classes)
            target: Ground truth labels (batch,)
            top_k: K values for top-k accuracy
            
        Returns:
            Dictionary with top-k accuracy values
        """
        max_k = max(top_k)
        batch_size = target.size(0)
        
        _, pred = output.topk(max_k, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        results = {}
        for k in top_k:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            results[f"top_{k}"] = (correct_k.item() / batch_size) * 100.0
        
        return results
    
    @staticmethod
    def precision_recall_f1(
        output: torch.Tensor,
        target: torch.Tensor,
        num_classes: int,
        average: str = "macro",
    ) -> Dict[str, float]:
        """
        Calculate precision, recall, and F1 score.
        
        Args:
            output: Model predictions (batch, num_classes)
            target: Ground truth labels (batch,)
            num_classes: Number of classes
            average: Averaging method ('macro', 'micro', 'weighted')
            
        Returns:
            Dictionary with precision, recall, and F1 scores
        """
        pred = output.argmax(dim=1)
        
        # Compute confusion matrix
        conf_matrix = MetricsCalculator.confusion_matrix(pred, target, num_classes)
        
        # Calculate per-class metrics
        true_positives = np.diag(conf_matrix)
        false_positives = conf_matrix.sum(axis=0) - true_positives
        false_negatives = conf_matrix.sum(axis=1) - true_positives
        true_negatives = conf_matrix.sum() - (true_positives + false_positives + false_negatives)
        
        precision = true_positives / (true_positives + false_positives + 1e-10)
        recall = true_positives / (true_positives + false_negatives + 1e-10)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
        
        if average == "macro":
            precision = np.mean(precision)
            recall = np.mean(recall)
            f1 = np.mean(f1)
        elif average == "micro":
            tp_sum = np.sum(true_positives)
            fp_sum = np.sum(false_positives)
            fn_sum = np.sum(false_negatives)
            precision = tp_sum / (tp_sum + fp_sum + 1e-10)
            recall = tp_sum / (tp_sum + fn_sum + 1e-10)
            f1 = 2 * precision * recall / (precision + recall + 1e-10)
        elif average == "weighted":
            weights = conf_matrix.sum(axis=1) / conf_matrix.sum()
            precision = np.average(precision, weights=weights)
            recall = np.average(recall, weights=weights)
            f1 = np.average(f1, weights=weights)
        
        return {
            "precision": float(precision * 100),
            "recall": float(recall * 100),
            "f1_score": float(f1 * 100),
        }
    
    @staticmethod
    def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> np.ndarray:
        """
        Compute confusion matrix.
        
        Args:
            pred: Predicted labels
            target: Ground truth labels
            num_classes: Number of classes
            
        Returns:
            Confusion matrix as numpy array
        """
        conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
        for t, p in zip(target, pred):
            conf_matrix[t, p] += 1
        return conf_matrix
    
    @staticmethod
    def model_size_mb(model: nn.Module) -> float:
        """
        Calculate model size in megabytes.
        
        Args:
            model: PyTorch model
            
        Returns:
            Model size in MB
        """
        param_size = 0
        for param in model.parameters():
            param_size += param.numel() * param.element_size()
        
        buffer_size = 0
        for buffer in model.buffers():
            buffer_size += buffer.numel() * buffer.element_size()
        
        total_size = param_size + buffer_size
        return total_size / (1024 ** 2)
    
    @staticmethod
    def sparsity(model: nn.Module) -> float:
        """
        Calculate overall model sparsity.
        
        Args:
            model: PyTorch model
            
        Returns:
            Sparsity ratio (0.0 to 1.0)
        """
        total_zeros = 0
        total_elements = 0
        
        for name, module in model.named_modules():
            if hasattr(module, 'weight'):
                weight = module.weight
                total_zeros += (weight == 0).sum().item()
                total_elements += weight.numel()
        
        return total_zeros / total_elements if total_elements > 0 else 0.0
    
    @staticmethod
    def compression_ratio(model: nn.Module) -> float:
        """
        Calculate compression ratio (dense / sparse).
        
        Args:
            model: PyTorch model
            
        Returns:
            Compression ratio
        """
        non_zero_params = 0
        total_params = 0
        
        for module in model.modules():
            if hasattr(module, 'weight'):
                weight = module.weight
                non_zero_params += (weight != 0).sum().item()
                total_params += weight.numel()
        
        return total_params / non_zero_params if non_zero_params > 0 else 1.0
    
    @staticmethod
    def flops(model: nn.Module, input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224)) -> int:
        """
        Estimate FLOPs for inference.
        
        Args:
            model: PyTorch model
            input_shape: Input tensor shape
            
        Returns:
            Estimated FLOPs
        """
        try:
            from torchprofile import profile_macs
            x = torch.randn(input_shape)
            macs = profile_macs(model, x)
            return int(macs * 2)
        except ImportError:
            return 0
    
    @staticmethod
    def latency_ms(
        model: nn.Module,
        input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
        warmup: int = 10,
        iterations: int = 100,
    ) -> Dict[str, float]:
        """
        Measure inference latency.
        
        Args:
            model: PyTorch model
            input_shape: Input tensor shape
            warmup: Number of warmup iterations
            iterations: Number of timing iterations
            
        Returns:
            Dictionary with latency statistics
        """
        model.eval()
        device = next(model.parameters()).device
        dummy_input = torch.randn(input_shape).to(device)
        
        times = []
        
        with torch.no_grad():
            # Warmup
            for _ in range(warmup):
                _ = model(dummy_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            # Timing
            for _ in range(iterations):
                start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                
                if device.type == "cuda":
                    start.record()
                    _ = model(dummy_input)
                    end.record()
                    torch.cuda.synchronize()
                    times.append(start.elapsed_time(end))
                else:
                    start_time = __import__('time').perf_counter()
                    _ = model(dummy_input)
                    times.append((__import__('time').perf_counter() - start_time) * 1000)
        
        times = np.array(times)
        
        return {
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
            "p50_ms": float(np.percentile(times, 50)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
        }
    
    @staticmethod
    def throughput(
        model: nn.Module,
        input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
        warmup: int = 10,
        time_limit: float = 5.0,
    ) -> Dict[str, float]:
        """
        Measure inference throughput.
        
        Args:
            model: PyTorch model
            input_shape: Input tensor shape
            warmup: Number of warmup iterations
            time_limit: Maximum time to run (seconds)
            
        Returns:
            Dictionary with throughput metrics
        """
        model.eval()
        device = next(model.parameters()).device
        dummy_input = torch.randn(input_shape).to(device)
        
        with torch.no_grad():
            # Warmup
            for _ in range(warmup):
                _ = model(dummy_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            # Measure
            start_time = __import__('time').perf_counter()
            samples_processed = 0
            
            while __import__('time').perf_counter() - start_time < time_limit:
                for _ in range(10):
                    _ = model(dummy_input)
                    samples_processed += 1
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            elapsed = __import__('time').perf_counter() - start_time
            throughput = samples_processed / elapsed
            
            return {
                "samples_per_sec": float(throughput),
                "total_samples": samples_processed,
                "elapsed_sec": float(elapsed),
            }
    
    @staticmethod
    def efficiency_score(accuracy: float, latency_ms: float) -> float:
        """
        Calculate efficiency score (accuracy / latency).
        
        Args:
            accuracy: Top-1 accuracy (percentage)
            latency_ms: Mean latency in milliseconds
            
        Returns:
            Efficiency score
        """
        return accuracy / latency_ms if latency_ms > 0 else 0
    
    @staticmethod
    def memory_footprint(model: nn.Module) -> Dict[str, float]:
        """
        Calculate memory footprint.
        
        Args:
            model: PyTorch model
            
        Returns:
            Dictionary with memory metrics
        """
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        total_size = param_size + buffer_size
        
        return {
            "parameters_bytes": param_size,
            "buffers_bytes": buffer_size,
            "total_bytes": total_size,
            "total_mb": total_size / (1024 ** 2),
        }
    
    @staticmethod
    def compute_all_metrics(
        model: nn.Module,
        output: torch.Tensor,
        target: torch.Tensor,
        input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
    ) -> Dict[str, Any]:
        """
        Compute all metrics for a model.
        
        Args:
            model: PyTorch model
            output: Model predictions
            target: Ground truth labels
            input_shape: Input tensor shape
            
        Returns:
            Dictionary with all metrics
        """
        metrics = {}
        
        # Accuracy
        metrics.update(MetricsCalculator.accuracy(output, target))
        
        # Model size
        metrics["model_size_mb"] = MetricsCalculator.model_size_mb(model)
        
        # Sparsity
        metrics["sparsity"] = MetricsCalculator.sparsity(model)
        
        # Compression ratio
        metrics["compression_ratio"] = MetricsCalculator.compression_ratio(model)
        
        # FLOPs
        metrics["flops"] = MetricsCalculator.flops(model, input_shape)
        
        # Memory
        metrics.update(MetricsCalculator.memory_footprint(model))
        
        return metrics


class MovingAverage:
    """Moving average calculator for smooth metrics"""
    
    def __init__(self, window_size: int = 10):
        self.window_size = window_size
        self.values: List[float] = []
        
    def update(self, value: float) -> float:
        self.values.append(value)
        if len(self.values) > self.window_size:
            self.values = self.values[-self.window_size:]
        return self.get()
    
    def get(self) -> float:
        return np.mean(self.values) if self.values else 0.0


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0

