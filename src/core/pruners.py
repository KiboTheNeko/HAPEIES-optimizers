"""
Model Pruners Module

Implements various pruning algorithms for neural network compression.
Supports unstructured, structured, and gradual pruning strategies.
"""

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import copy
import numpy as np


class PruningMethod(Enum):
    """Enum for supported pruning methods"""
    L1_UNSTRUCTURED = "l1_unstructured"
    L2_UNSTRUCTURED = "l2_unstructured"
    RANDOM_UNSTRUCTURED = "random_unstructured"
    MAGNITUDE = "magnitude"
    GRADIENT = "gradient"
    STRUCTURED = "structured"
    LN_STRUCTURED = "ln_structured"


class BasePruner(ABC):
    """Abstract base class for all pruning algorithms"""
    
    def __init__(
        self,
        initial_sparsity: float = 0.0,
        final_sparsity: float = 0.5,
        pruning_step: float = 0.1,
        schedule: str = "linear",
        round_to: int = 8,
    ):
        """
        Initialize the pruner.
        
        Args:
            initial_sparsity: Starting sparsity level
            final_sparsity: Target sparsity level
            pruning_step: Amount to increase sparsity at each step
            schedule: Sparsity schedule ("linear", "cubic", "polynomial")
            round_to: Round weights to be divisible by this after pruning
        """
        self.initial_sparsity = initial_sparsity
        self.final_sparsity = final_sparsity
        self.pruning_step = pruning_step
        self.schedule = schedule
        self.round_to = round_to
        self.current_sparsity = initial_sparsity
        
    @abstractmethod
    def compute_mask(self, tensor: torch.Tensor, amount: float) -> torch.Tensor:
        """Compute the pruning mask for a tensor"""
        pass
    
    @abstractmethod
    def get_pruning_method_name(self) -> str:
        """Return the name of the pruning method"""
        pass
    
    def sparsity_schedule(self, epoch: int, total_epochs: int) -> float:
        """
        Compute sparsity level based on epoch and schedule.
        
        Args:
            epoch: Current epoch
            total_epochs: Total number of pruning epochs
            
        Returns:
            Current sparsity level
        """
        progress = min(epoch / max(total_epochs - 1, 1), 1.0)
        
        if self.schedule == "linear":
            return self.initial_sparsity + (self.final_sparsity - self.initial_sparsity) * progress
        elif self.schedule == "cubic":
            return self.initial_sparsity + (self.final_sparsity - self.initial_sparsity) * (progress ** 3)
        elif self.schedule == "polynomial":
            return self.initial_sparsity + (self.final_sparsity - self.initial_sparsity) * (progress ** 2)
        else:
            return self.initial_sparsity + (self.final_sparsity - self.initial_sparsity) * progress
    
    def apply_pruning(self, model: nn.Module, sparsity: Optional[float] = None) -> None:
        """
        Apply pruning to all eligible layers in a model.
        
        Args:
            model: PyTorch model to prune
            sparsity: Sparsity level (uses current_sparsity if None)
        """
        if sparsity is None:
            sparsity = self.current_sparsity
            
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if hasattr(module, 'weight'):
                    mask = self.compute_mask(module.weight, sparsity)
                    prune.custom_from_mask(module, name='weight', mask=mask)
    
    def remove_pruning(self, model: nn.Module) -> None:
        """
        Remove pruning reparameterization and make it permanent.
        
        Args:
            model: Pruned PyTorch model
        """
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if hasattr(module, 'weight'):
                    prune.remove(module, 'weight')
    
    def get_model_sparsity(self, model: nn.Module) -> float:
        """
        Calculate overall model sparsity.
        
        Args:
            model: PyTorch model
            
        Returns:
            Overall sparsity ratio (0.0 to 1.0)
        """
        total_params = 0
        zero_params = 0
        
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if hasattr(module, 'weight'):
                    weight = module.weight
                    total_params += weight.numel()
                    zero_params += (weight == 0).sum().item()
        
        if total_params == 0:
            return 0.0
        return zero_params / total_params
    
    def get_layer_sparsity(self, model: nn.Module) -> Dict[str, float]:
        """
        Calculate sparsity per layer.
        
        Args:
            model: PyTorch model
            
        Returns:
            Dictionary mapping layer names to sparsity ratios
        """
        layer_sparsity = {}
        
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if hasattr(module, 'weight'):
                    weight = module.weight
                    sparsity = (weight == 0).sum().item() / weight.numel()
                    layer_sparsity[name] = sparsity
        
        return layer_sparsity


class L1UnstructuredPruner(BasePruner):
    """L1-norm based unstructured pruning"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
    def compute_mask(self, tensor: torch.Tensor, amount: float) -> torch.Tensor:
        """Compute L1-norm based pruning mask"""
        return prune.L1Unstructured.apply(tensor, amount)
    
    def get_pruning_method_name(self) -> str:
        return PruningMethod.L1_UNSTRUCTURED.value


class L2UnstructuredPruner(BasePruner):
    """L2-norm based unstructured pruning"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
    def compute_mask(self, tensor: torch.Tensor, amount: float) -> torch.Tensor:
        """Compute L2-norm based pruning mask"""
        return prune.L2Unstructured.apply(tensor, amount)
    
    def get_pruning_method_name(self) -> str:
        return PruningMethod.L2_UNSTRUCTURED.value


class MagnitudePruner(BasePruner):
    """Magnitude-based pruning (removes smallest weights)"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
    def compute_mask(self, tensor: torch.Tensor, amount: float) -> torch.Tensor:
        """Compute magnitude-based pruning mask"""
        # Custom magnitude pruning
        threshold = torch.quantile(tensor.abs().float(), amount)
        mask = tensor.abs() >= threshold
        return mask.to(tensor.dtype)
    
    def get_pruning_method_name(self) -> str:
        return PruningMethod.MAGNITUDE.value


class RandomPruner(BasePruner):
    """Random unstructured pruning"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
    def compute_mask(self, tensor: torch.Tensor, amount: float) -> torch.Tensor:
        """Compute random pruning mask"""
        return prune.RandomUnstructured.apply(tensor, amount)
    
    def get_pruning_method_name(self) -> str:
        return PruningMethod.RANDOM_UNSTRUCTURED.value


class StructuredPruner(BasePruner):
    """Structured pruning (removes channels/neurons)"""
    
    def __init__(
        self,
        initial_sparsity: float = 0.0,
        final_sparsity: float = 0.5,
        pruning_step: float = 0.1,
        schedule: str = "linear",
        round_to: int = 8,
        n: int = 1,  # L-n norm order
    ):
        super().__init__(initial_sparsity, final_sparsity, pruning_step, schedule, round_to)
        self.n = n
        
    def compute_mask(self, tensor: torch.Tensor, amount: float) -> torch.Tensor:
        """Compute structured pruning mask based on channel L-n norm"""
        if isinstance(tensor, nn.Conv2d):
            # For Conv2d, prune output channels
            n_dims = tensor.weight.shape[1:]  # Keep batch dim, prune channel dim
            l2_norms = torch.norm(tensor.weight, p=self.n, dim=(1, 2, 3))
        elif isinstance(tensor, nn.Linear):
            # For Linear, prune output neurons
            l2_norms = torch.norm(tensor.weight, p=self.n, dim=1)
        else:
            l2_norms = torch.norm(tensor, p=self.n)
        
        threshold = torch.quantile(l2_norms.float(), amount)
        mask = l2_norms >= threshold
        return mask.to(tensor.dtype)
    
    def get_pruning_method_name(self) -> str:
        return PruningMethod.STRUCTURED.value


class GradualPruner:
    """
    Gradual pruner that increases sparsity over time.
    Combines pruning with training for iterative magnitude pruning.
    """
    
    def __init__(
        self,
        pruner: BasePruner,
        pruning_epochs: List[int],
        finetune_epochs: int = 0,
    ):
        """
        Initialize gradual pruner.
        
        Args:
            pruner: Base pruner instance
            pruning_epochs: Epochs at which to prune
            finetune_epochs: Epochs to finetune after pruning
        """
        self.pruner = pruner
        self.pruning_epochs = pruning_epochs
        self.finetune_epochs = finetune_epochs
        self.current_epoch = 0
        self.pruning_index = 0
        
    def should_prune(self) -> bool:
        """Check if pruning should occur at current epoch"""
        return self.pruning_index < len(self.pruning_epochs) and \
               self.current_epoch >= self.pruning_epochs[self.pruning_index]
    
    def step(
        self,
        model: nn.Module,
        epoch: int,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> float:
        """
        Perform pruning step if needed.
        
        Args:
            model: Model to prune
            epoch: Current epoch
            optimizer: Optimizer for potential finetuning
            
        Returns:
            Current sparsity level
        """
        self.current_epoch = epoch
        
        if self.should_prune():
            target_sparsity = self.pruner.final_sparsity
            current_sparsity = self.pruner.current_sparsity
            
            # Increase sparsity
            self.pruner.current_sparsity = min(
                current_sparsity + self.pruner.pruning_step,
                target_sparsity
            )
            
            self.pruner.apply_pruning(model)
            self.pruning_index += 1
            
            print(f"Pruning at epoch {epoch}: sparsity = {self.pruner.current_sparsity:.2%}")
        
        return self.pruner.current_sparsity
    
    def get_sparsity(self) -> float:
        """Get current sparsity level"""
        return self.pruner.current_sparsity


def get_pruner(method: str, **kwargs) -> BasePruner:
    """
    Factory function to get a pruner by name.
    
    Args:
        method: Pruning method name
        **kwargs: Additional arguments for pruner
        
    Returns:
        BasePruner instance
    """
    pruners = {
        PruningMethod.L1_UNSTRUCTURED.value: L1UnstructuredPruner,
        PruningMethod.L2_UNSTRUCTURED.value: L2UnstructuredPruner,
        PruningMethod.RANDOM_UNSTRUCTURED.value: RandomPruner,
        PruningMethod.MAGNITUDE.value: MagnitudePruner,
        PruningMethod.STRUCTURED.value: StructuredPruner,
    }
    
    if method not in pruners:
        raise ValueError(f"Unknown pruning method: {method}")
    
    return pruners[method](**kwargs)


class PruningCallback:
    """
    Callback class for integration with training loops.
    """
    
    def __init__(self, gradual_pruner: GradualPruner):
        self.gradual_pruner = gradual_pruner
        
    def on_epoch_end(
        self,
        model: nn.Module,
        epoch: int,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> float:
        """Called at the end of each training epoch"""
        return self.gradual_pruner.step(model, epoch, optimizer)
    
    def on_train_end(self, model: nn.Module) -> None:
        """Called at the end of training"""
        self.gradual_pruner.pruner.remove_pruning(model)
        
    def get_sparsity(self) -> float:
        """Get current sparsity"""
        return self.gradual_pruner.get_sparsity()

