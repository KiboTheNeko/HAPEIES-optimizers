"""
Dataset Manager Module

Handles dataset downloading, preparation, and DataLoader creation
for various benchmark datasets.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from typing import Dict, List, Optional, Any, Tuple, Callable
from pathlib import Path
import urllib.request
import zipfile
import os
from enum import Enum


class DatasetName(Enum):
    """Supported datasets"""
    IMAGENET = "imagenet"
    CIFAR10 = "cifar10"
    CIFAR100 = "cifar100"
    MNIST = "mnist"
    CUSTOM = "custom"


class TransformType(Enum):
    """Image transformation types"""
    DEFAULT = "default"
    CENTER_CROP = "center_crop"
    RANDOM_CROP = "random_crop"
    RESIZE_CROP = "resize_crop"
    NO_AUGMENT = "no_augment"


class DatasetManager:
    """Manages dataset downloading and preparation"""
    
    def __init__(self, data_root: str = "./data"):
        """
        Initialize dataset manager.
        
        Args:
            data_root: Root directory for datasets
        """
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        
    def get_transforms(self, transform_type: TransformType = TransformType.DEFAULT, image_size: int = 224) -> Dict[str, transforms.Compose]:
        """
        Get image transforms for training and evaluation.
        
        Args:
            transform_type: Type of transformation
            image_size: Target image size
            
        Returns:
            Dictionary with 'train' and 'val' transforms
        """
        if transform_type == TransformType.DEFAULT:
            train_transform = transforms.Compose([
                transforms.RandomResizedCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            val_transform = transforms.Compose([
                transforms.Resize(int(image_size * 1.14)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        elif transform_type == TransformType.CENTER_CROP:
            train_transform = val_transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        elif transform_type == TransformType.NO_AUGMENT:
            train_transform = val_transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            train_transform = val_transform = transforms.Compose([
                transforms.ToTensor(),
            ])
        
        return {"train": train_transform, "val": val_transform}
    
    def get_imagenet_transforms(self, image_size: int = 224) -> Dict[str, transforms.Compose]:
        """Get ImageNet-standard transforms"""
        return self.get_transforms(TransformType.DEFAULT, image_size)
    
    def get_cifar_transforms(self, image_size: int = 32) -> Dict[str, transforms.Compose]:
        """Get CIFAR-standard transforms"""
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
        ])
        val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
        ])
        return {"train": train_transform, "val": val_transform}
    
    def create_dataloader(
        self,
        dataset_name: str,
        split: str = "val",
        batch_size: int = 32,
        num_workers: int = 4,
        transform_type: TransformType = TransformType.DEFAULT,
    ) -> DataLoader:
        """
        Create a DataLoader for the specified dataset.
        
        Args:
            dataset_name: Name of the dataset
            split: Dataset split ('train', 'val', 'test')
            batch_size: Batch size
            num_workers: Number of data loading workers
            transform_type: Type of transformation
            
        Returns:
            PyTorch DataLoader
        """
        dataset_name = dataset_name.lower()
        split_key = "train" if split == "train" else "val"
        
        if dataset_name == "imagenet":
            transforms_dict = self.get_imagenet_transforms()
            root = self.data_root / "imagenet"
            dataset = datasets.ImageNet(root=str(root), split=split_key, transform=transforms_dict[split_key])
        
        elif dataset_name == "cifar10":
            transforms_dict = self.get_cifar_transforms()
            dataset = datasets.CIFAR10(root=str(self.data_root / "cifar10"), train=(split_key == "train"), download=True, transform=transforms_dict[split_key])
        
        elif dataset_name == "cifar100":
            transforms_dict = self.get_cifar_transforms()
            dataset = datasets.CIFAR100(root=str(self.data_root / "cifar100"), train=(split_key == "train"), download=True, transform=transforms_dict[split_key])
        
        elif dataset_name == "mnist":
            train = split_key == "train"
            dataset = datasets.MNIST(root=str(self.data_root / "mnist"), train=train, download=True, transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]))
        
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split_key == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split_key == "train"),
        )
        
        return dataloader
    
    def get_dataset_size(self, dataset_name: str, split: str = "train") -> int:
        """Get the size of a dataset"""
        dataset_name = dataset_name.lower()
        split = split.lower()
        
        sizes = {
            "imagenet": {"train": 1281167, "val": 50000},
            "cifar10": {"train": 50000, "test": 10000},
            "cifar100": {"train": 50000, "test": 10000},
            "mnist": {"train": 60000, "test": 10000},
        }
        
        if dataset_name not in sizes:
            return 0
        return sizes[dataset_name].get(split, 0)
    
    def get_num_classes(self, dataset_name: str) -> int:
        """Get the number of classes in a dataset"""
        num_classes = {
            "imagenet": 1000,
            "cifar10": 10,
            "cifar100": 100,
            "mnist": 10,
        }
        return num_classes.get(dataset_name.lower(), 10)


class SubsetDataset(Dataset):
    """Wrapper for creating dataset subsets"""
    
    def __init__(self, dataset: Dataset, subset_size: int = None, shuffle: bool = False):
        self.dataset = dataset
        if subset_size is not None and subset_size < len(dataset):
            indices = list(range(len(dataset)))
            if shuffle:
                import random
                random.shuffle(indices)
            indices = indices[:subset_size]
            self.indices = indices
        else:
            self.indices = list(range(len(dataset)))
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.dataset[self.indices[idx]]


def get_dataset(name: str, **kwargs) -> DatasetManager:
    """Factory function to get dataset manager"""
    return DatasetManager(**kwargs)


def create_dataloaders(
    dataset_name: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
) -> Dict[str, DataLoader]:
    """
    Create train and validation dataloaders.
    
    Args:
        dataset_name: Name of the dataset
        batch_size: Batch size
        num_workers: Number of data loading workers
        image_size: Input image size
        
    Returns:
        Dictionary with 'train' and 'val' DataLoaders
    """
    manager = DatasetManager()
    return {
        "train": manager.create_dataloader(dataset_name, split="train", batch_size=batch_size, num_workers=num_workers),
        "val": manager.create_dataloader(dataset_name, split="val", batch_size=batch_size, num_workers=num_workers),
    }

