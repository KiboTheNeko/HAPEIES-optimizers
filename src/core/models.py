"""
Models Module

Provides model architectures and utilities for HAPIES v4.
Includes standard vision models with pruning support.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Type, Any, Tuple
from enum import Enum
import torchvision.models as torchvision_models
from torchvision.models import ResNet50_Weights, ResNet18_Weights, ResNet34_Weights


class ModelType(Enum):
    """Enum for supported model architectures"""
    RESNET18 = "resnet18"
    RESNET34 = "resnet34"
    RESNET50 = "resnet50"
    RESNET101 = "resnet101"
    MOBILENET_V2 = "mobilenet_v2"
    MOBILENET_V3_SMALL = "mobilenet_v3_small"
    MOBILENET_V3_LARGE = "mobilenet_v3_large"
    EFFICIENTNET_B0 = "efficientnet_b0"
    EFFICIENTNET_B1 = "efficientnet_b1"
    EFFICIENTNET_B2 = "efficientnet_b2"
    REGNET_Y_400MF = "regnet_y_400mf"
    VGG16 = "vgg16"


def get_model(
    name: str,
    num_classes: int = 1000,
    pretrained: bool = True,
    **kwargs,
) -> nn.Module:
    """
    Factory function to create models by name.
    
    Args:
        name: Model architecture name
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        **kwargs: Additional arguments
        
    Returns:
        PyTorch model instance
    """
    name = name.lower()
    
    # ResNet variants
    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = torchvision_models.resnet18(weights=weights)
    elif name == "resnet34":
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        model = torchvision_models.resnet34(weights=weights)
    elif name == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = torchvision_models.resnet50(weights=weights)
    elif name == "resnet101":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = torchvision_models.resnet101(weights=weights)
    
    # MobileNet variants
    elif name == "mobilenet_v2":
        weights = torchvision_models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = torchvision_models.mobilenet_v2(weights=weights)
    elif name == "mobilenet_v3_small":
        weights = torchvision_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = torchvision_models.mobilenet_v3_small(weights=weights)
    elif name == "mobilenet_v3_large":
        weights = torchvision_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = torchvision_models.mobilenet_v3_large(weights=weights)
    
    # EfficientNet variants
    elif name == "efficientnet_b0":
        weights = torchvision_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = torchvision_models.efficientnet_b0(weights=weights)
    elif name == "efficientnet_b1":
        weights = torchvision_models.EfficientNet_B1_Weights.DEFAULT if pretrained else None
        model = torchvision_models.efficientnet_b1(weights=weights)
    elif name == "efficientnet_b2":
        weights = torchvision_models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
        model = torchvision_models.efficientnet_b2(weights=weights)
    
    # RegNet
    elif name == "regnet_y_400mf":
        weights = torchvision_models.RegNet_Y_400MF_Weights.DEFAULT if pretrained else None
        model = torchvision_models.regnet_y_400mf(weights=weights)
    
    # VGG
    elif name == "vgg16":
        weights = torchvision_models.VGG16_Weights.DEFAULT if pretrained else None
        model = torchvision_models.vgg16(weights=weights)
    
    else:
        raise ValueError(f"Unknown model architecture: {name}")
    
    # Modify classifier/head for custom number of classes
    if num_classes != 1000:
        if hasattr(model, 'fc'):
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
        elif hasattr(model, 'classifier'):
            if isinstance(model.classifier, nn.Sequential):
                in_features = model.classifier[-1].in_features
                model.classifier[-1] = nn.Linear(in_features, num_classes)
            else:
                model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        elif hasattr(model, 'avgpool'):
            in_features = 1280  # EfficientNet specific
            model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model


def count_parameters(model: nn.Module) -> int:
    """Count total number of parameters in a model"""
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """Count number of trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model: nn.Module) -> Dict[str, Any]:
    """
    Get comprehensive information about a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with model statistics
    """
    total_params = count_parameters(model)
    trainable_params = count_trainable_parameters(model)
    
    # Calculate FLOPs (simplified estimate)
    flops_estimate = estimate_flops(model)
    
    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "non_trainable_parameters": total_params - trainable_params,
        "estimated_flops": flops_estimate,
        "parameter_size_mb": total_params * 4 / (1024**2),  # FP32
        "model_size_mb": total_params * 4 / (1024**2),
    }


def estimate_flops(model: nn.Module, input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)) -> int:
    """
    Estimate FLOPs for inference.
    
    Args:
        model: PyTorch model
        input_size: Input tensor shape (batch, channels, height, width)
        
    Returns:
        Estimated FLOPs
    """
    try:
        from torchprofile import profile_macs
        x = torch.randn(input_size)
        macs = profile_macs(model, x)
        return int(macs * 2)  # FLOPs ~= 2 * MACs
    except ImportError:
        # Fallback: use a simplified estimate
        return _estimate_flops_fallback(model)


def _estimate_flops_fallback(model: nn.Module) -> int:
    """Simplified FLOPs estimation without torchprofile"""
    total_flops = 0
    
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            out_channels = module.out_channels
            in_channels = module.in_channels
            kernel_h, kernel_w = module.kernel_size
            out_h = 1  # Simplified
            out_w = 1
            
            if isinstance(module, nn.Conv2d):
                if module.output_size is not None:
                    out_h, out_w = module.output_size
                else:
                    # Simplified calculation
                    out_h = 224 // (module.stride[0] if isinstance(module.stride, tuple) else module.stride)
                    out_w = 224 // (module.stride[1] if isinstance(module.stride, tuple) else module.stride)
            
            flops_per_conv = out_h * out_w * out_channels * in_channels * kernel_h * kernel_w
            total_flops += flops_per_conv
        
        elif isinstance(module, nn.Linear):
            in_features = module.in_features
            out_features = module.out_features
            total_flops += in_features * out_features
    
    return total_flops


class PrunableModelWrapper(nn.Module):
    """
    Wrapper class that makes models prunable and tracks sparsity.
    """
    
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.sparsity = 0.0
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    
    def make_prunable(
        self,
        pruning_method: str = "unstructured",
        amount: float = 0.5,
    ) -> None:
        """
        Make model prunable using torch's pruning utilities.
        
        Args:
            pruning_method: Pruning method to use
            amount: Amount of parameters to prune
        """
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if pruning_method == "unstructured":
                    prune.L1Unstructured.apply(module, name='weight', amount=amount)
                elif pruning_method == "structured":
                    prune.LnStructured.apply(module, name='weight', amount=amount, n=2, dim=0)
    
    def remove_pruning(self) -> None:
        """Remove pruning reparameterization"""
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if hasattr(module, 'weight_mask'):
                    prune.remove(module, 'weight')
    
    def get_sparsity(self) -> float:
        """Calculate overall model sparsity"""
        total_zeros = 0
        total_elements = 0
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if hasattr(module, 'weight'):
                    weight = module.weight
                    total_zeros += (weight == 0).sum().item()
                    total_elements += weight.numel()
        
        if total_elements == 0:
            return 0.0
        self.sparsity = total_zeros / total_elements
        return self.sparsity
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model info with sparsity tracking"""
        info = get_model_info(self.model)
        info["current_sparsity"] = self.get_sparsity()
        return info


# Alias for convenience
create_model = get_model

