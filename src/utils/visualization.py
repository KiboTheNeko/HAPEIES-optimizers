"""
Visualization Module

Provides plotting and visualization utilities for HAPIES v4.
Includes accuracy/latency curves, sparsity analysis, and hardware comparisons.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import seaborn as sns
from collections import defaultdict


# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class Plotter:
    """Main visualization class for HAPIES v4"""
    
    def __init__(self, output_dir: str = "./results"):
        """
        Initialize plotter.
        
        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_accuracy_vs_latency(
        self,
        results: List[Dict[str, Any]],
        save_name: str = "accuracy_vs_latency.png",
        show: bool = False,
    ) -> None:
        """
        Plot accuracy vs latency for different models.
        
        Args:
            results: List of result dictionaries
            save_name: Filename to save plot
            show: Whether to display the plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        models = [r.get("model_name", f"Model {i}") for r in results]
        accuracy = [r.get("top1_accuracy", 0) for r in results]
        latency = [r.get("latency_mean", 0) for r in results]
        
        scatter = ax.scatter(latency, accuracy, c=range(len(results)), cmap="viridis", s=200, alpha=0.8)
        
        for i, model in enumerate(models):
            ax.annotate(model, (latency[i], accuracy[i]), xytext=(5, 5), textcoords="offset points", fontsize=9)
        
        ax.set_xlabel("Latency (ms)", fontsize=12)
        ax.set_ylabel("Top-1 Accuracy (%)", fontsize=12)
        ax.set_title("Accuracy vs Latency Comparison", fontsize=14)
        
        plt.colorbar(scatter, ax=ax, label="Model Index")
        
        self._save_plot(fig, save_name)
        if show:
            plt.show()
        plt.close()
    
    def plot_sparsity_impact(
        self,
        sparsity_results: Dict[float, Dict[str, Any]],
        save_name: str = "sparsity_impact.png",
        show: bool = False,
    ) -> None:
        """
        Plot the impact of sparsity on accuracy and latency.
        
        Args:
            sparsity_results: Dictionary mapping sparsity to results
            save_name: Filename to save plot
            show: Whether to display the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        sparsities = sorted(sparsity_results.keys())
        
        # Accuracy vs Sparsity
        accuracies = [sparsity_results[s].get("top1_accuracy", 0) for s in sparsities]
        ax1.plot(sparsities, accuracies, 'b-o', linewidth=2, markersize=8)
        ax1.set_xlabel("Sparsity", fontsize=12)
        ax1.set_ylabel("Top-1 Accuracy (%)", fontsize=12)
        ax1.set_title("Accuracy vs Sparsity", fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # Latency vs Sparsity
        latencies = [sparsity_results[s].get("latency_mean", 0) for s in sparsities]
        ax2.plot(sparsities, latencies, 'r-o', linewidth=2, markersize=8)
        ax2.set_xlabel("Sparsity", fontsize=12)
        ax2.set_ylabel("Latency (ms)", fontsize=12)
        ax2.set_title("Latency vs Sparsity", fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_plot(fig, save_name)
        if show:
            plt.show()
        plt.close()
    
    def plot_model_comparison(
        self,
        results: List[Dict[str, Any]],
        metrics: List[str] = ["top1_accuracy", "latency_mean", "throughput_samples_per_sec"],
        save_name: str = "model_comparison.png",
        show: bool = False,
    ) -> None:
        """
        Create grouped bar chart comparing multiple models across metrics.
        
        Args:
            results: List of result dictionaries
            metrics: Metrics to compare
            save_name: Filename to save plot
            show: Whether to display the plot
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        models = [r.get("model_name", f"Model {i}") for r in results]
        x = np.arange(len(models))
        width = 0.25
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(metrics)))
        
        for i, metric in enumerate(metrics):
            values = [r.get(metric, 0) for r in results]
            # Normalize values for visualization
            max_val = max(values) if max(values) > 0 else 1
            normalized = [v / max_val * 100 for v in values]
            ax.bar(x + i * width, normalized, width, label=metric.replace("_", " ").title(), color=colors[i])
        
        ax.set_xlabel("Model", fontsize=12)
        ax.set_ylabel("Normalized Score (%)", fontsize=12)
        ax.set_title("Model Comparison", fontsize=14)
        ax.set_xticks(x + width * (len(metrics) - 1) / 2)
        ax.set_xticklabels(models, rotation=45, ha="right")
        ax.legend()
        
        self._save_plot(fig, save_name)
        if show:
            plt.show()
        plt.close()
    
    def plot_training_curve(
        self,
        epochs: List[int],
        train_losses: List[float],
        val_losses: Optional[List[float]] = None,
        val_accuracies: Optional[List[float]] = None,
        save_name: str = "training_curve.png",
        show: bool = False,
    ) -> None:
        """
        Plot training and validation curves.
        
        Args:
            epochs: List of epoch numbers
            train_losses: Training loss values
            val_losses: Validation loss values
            val_accuracies: Validation accuracy values
            save_name: Filename to save plot
            show: Whether to display the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss curve
        ax1.plot(epochs, train_losses, 'b-', label="Train Loss", linewidth=2)
        if val_losses:
            ax1.plot(epochs, val_losses, 'r-', label="Val Loss", linewidth=2)
        ax1.set_xlabel("Epoch", fontsize=12)
        ax1.set_ylabel("Loss", fontsize=12)
        ax1.set_title("Training Loss", fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy curve
        if val_accuracies:
            ax2.plot(epochs, val_accuracies, 'g-', label="Val Accuracy", linewidth=2)
            ax2.set_xlabel("Epoch", fontsize=12)
            ax2.set_ylabel("Accuracy (%)", fontsize=12)
            ax2.set_title("Validation Accuracy", fontsize=14)
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_plot(fig, save_name)
        if show:
            plt.show()
        plt.close()
    
    def plot_resource_utilization(
        self,
        resource_history: List[Dict[str, float]],
        save_name: str = "resource_utilization.png",
        show: bool = False,
    ) -> None:
        """
        Plot hardware resource utilization over time.
        
        Args:
            resource_history: List of resource measurements
            save_name: Filename to save plot
            show: Whether to display the plot
        """
        if not resource_history:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        time_steps = list(range(len(resource_history)))
        
        # CPU Usage
        cpu_usage = [r.get("cpu_percent", 0) for r in resource_history]
        axes[0, 0].plot(time_steps, cpu_usage, 'b-', linewidth=2)
        axes[0, 0].set_xlabel("Time Step")
        axes[0, 0].set_ylabel("CPU Usage (%)")
        axes[0, 0].set_title("CPU Utilization")
        axes[0, 0].grid(True, alpha=0.3)
        
        # Memory Usage
        memory_usage = [r.get("cpu_memory_percent", 0) for r in resource_history]
        axes[0, 1].plot(time_steps, memory_usage, 'g-', linewidth=2)
        axes[0, 1].set_xlabel("Time Step")
        axes[0, 1].set_ylabel("Memory Usage (%)")
        axes[0, 1].set_title("Memory Utilization")
        axes[0, 1].grid(True, alpha=0.3)
        
        # GPU Memory
        if any("gpu_memory_used_mb" in r for r in resource_history):
            gpu_memory = [r.get("gpu_memory_used_mb", 0) for r in resource_history]
            axes[1, 0].plot(time_steps, gpu_memory, 'r-', linewidth=2)
            axes[1, 0].set_xlabel("Time Step")
            axes[1, 0].set_ylabel("GPU Memory (MB)")
            axes[1, 0].set_title("GPU Memory Usage")
            axes[1, 0].grid(True, alpha=0.3)
        
        # GPU Utilization
        if any("gpu_utilization_percent" in r for r in resource_history):
            gpu_util = [r.get("gpu_utilization_percent", 0) for r in resource_history]
            axes[1, 1].plot(time_steps, gpu_util, 'm-', linewidth=2)
            axes[1, 1].set_xlabel("Time Step")
            axes[1, 1].set_ylabel("GPU Utilization (%)")
            axes[1, 1].set_title("GPU Utilization")
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_plot(fig, save_name)
        if show:
            plt.show()
        plt.close()
    
    def create_summary_table(
        self,
        results: List[Dict[str, Any]],
        save_name: str = "summary_table.csv",
    ) -> pd.DataFrame:
        """
        Create a summary table of results and save to CSV.
        
        Args:
            results: List of result dictionaries
            save_name: Filename to save table
            
        Returns:
            Pandas DataFrame with results
        """
        df = pd.DataFrame(results)
        
        # Select and rename columns
        columns = {
            "model_name": "Model",
            "top1_accuracy": "Top-1 Accuracy (%)",
            "top5_accuracy": "Top-5 Accuracy (%)",
            "latency_mean": "Latency (ms)",
            "throughput_samples_per_sec": "Throughput (samples/s)",
            "total_parameters": "Parameters (M)",
            "estimated_flops": "FLOPs (G)",
        }
        
        df = df.rename(columns=columns)
        
        # Calculate derived columns
        if "Parameters (M)" in df.columns:
            df["Parameters (M)"] = df["Parameters (M)"] / 1e6
        if "FLOPs (G)" in df.columns:
            df["FLOPs (G)"] = df["FLOPs (G)"] / 1e9
        
        # Save to CSV
        filepath = self.output_dir / save_name
        df.to_csv(filepath, index=False)
        print(f"Summary table saved to: {filepath}")
        
        return df
    
    def _save_plot(self, fig: plt.Figure, save_name: str) -> None:
        """Save figure to output directory"""
        filepath = self.output_dir / save_name
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        print(f"Plot saved to: {filepath}")


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_name: str = "confusion_matrix.png",
    normalize: bool = True,
) -> None:
    """
    Plot confusion matrix.
    
    Args:
        confusion_matrix: 2D numpy array
        class_names: Optional list of class names
        save_name: Filename to save plot
        normalize: Whether to normalize the matrix
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    if normalize:
        cm = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        cm = confusion_matrix
        fmt = 'd'
    
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.close()


def plot_weight_distribution(
    weights: np.ndarray,
    save_name: str = "weight_distribution.png",
    bins: int = 100,
) -> None:
    """
    Plot distribution of model weights.
    
    Args:
        weights: Flattened numpy array of weights
        save_name: Filename to save plot
        bins: Number of histogram bins
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.hist(weights.flatten(), bins=bins, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Weight Value', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Weight Distribution', fontsize=14)
    
    # Add statistics
    mean_val = np.mean(weights)
    std_val = np.std(weights)
    ax.axvline(mean_val, color='r', linestyle='--', label=f'Mean: {mean_val:.4f}')
    ax.axvline(mean_val - std_val, color='g', linestyle=':', label=f'Std: {std_val:.4f}')
    ax.axvline(mean_val + std_val, color='g', linestyle=':')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.close()

