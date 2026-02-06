"""
Hardware Profiles Module

Defines hardware specifications and profiling capabilities for HAPIES v4.
Supports various hardware targets including CPUs, GPUs, and edge devices.
"""

import yaml
import torch
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum
import psutil
import GPUtil


class HardwareType(Enum):
    """Enum representing different hardware types"""
    CPU = "cpu"
    GPU = "gpu"
    TPU = "tpu"
    EDGE = "edge"


@dataclass
class HardwareProfile:
    """
    Dataclass representing a hardware profile with specifications.
    
    Attributes:
        name: Human-readable name of the hardware
        type: Hardware type (CPU, GPU, TPU, EDGE)
        vendor: Hardware vendor (nvidia, intel, amd, google, etc.)
        compute_units: Number of compute units/CUDA cores
        memory_gb: Available memory in GB
        max_frequency_ghz: Maximum clock frequency in GHz
        tensor_cores: Whether hardware supports tensor cores
        precision: Supported precision modes
        ops_per_cycle: Operations per cycle for CPU estimation
        cache_mb: Cache size in MB
        flops_peak: Peak FLOPS capability
        memory_bandwidth_gb_s: Memory bandwidth in GB/s
    """
    name: str
    type: HardwareType
    vendor: str = "unknown"
    compute_units: int = 1
    memory_gb: float = 1.0
    max_frequency_ghz: float = 1.0
    tensor_cores: bool = False
    precision: List[str] = field(default_factory=lambda: ["fp32"])
    ops_per_cycle: int = 1
    cache_mb: float = 0.0
    flops_peak: float = 0.0
    memory_bandwidth_gb_s: float = 0.0
    
    @property
    def memory_bytes(self) -> int:
        """Returns memory size in bytes"""
        return int(self.memory_gb * 1024**3)
    
    @property
    def flops_per_second(self) -> float:
        """Returns peak FLOPS based on specifications"""
        if self.flops_peak > 0:
            return self.flops_peak
        # Estimate based on frequency and compute units
        return self.compute_units * self.max_frequency_ghz * 1e9 * self.ops_per_cycle
    
    def supports_precision(self, precision: str) -> bool:
        """Check if hardware supports a specific precision mode"""
        return precision.lower() in [p.lower() for p in self.precision]
    
    def estimate_latency(self, flops_required: int, batch_size: int = 1) -> float:
        """
        Estimate inference latency in milliseconds.
        
        Args:
            flops_required: Total FLOPs for the operation
            batch_size: Batch size for inference
            
        Returns:
            Estimated latency in milliseconds
        """
        effective_flops = self.flops_per_second
        
        # Adjust for mixed precision if applicable
        if "fp16" in self.precision and "tensor_cores" in str(self.tensor_cores):
            effective_flops *= 2  # Tensor cores double FP16 throughput
            
        latency_seconds = flops_required / effective_flops
        return latency_seconds * 1000  # Convert to ms
    
    def get_optimal_batch_size(self, model_params: int, memory_fraction: float = 0.8) -> int:
        """
        Calculate optimal batch size based on available memory.
        
        Args:
            model_params: Number of model parameters
            memory_fraction: Fraction of memory to use
            
        Returns:
            Recommended batch size
        """
        available_bytes = self.memory_bytes * memory_fraction
        
        # Rough estimate: 4 bytes per parameter + activations overhead
        estimated_model_size = model_params * 4 * 4  # 4x for activations
        remaining_memory = available_bytes - estimated_model_size
        
        if remaining_memory <= 0:
            return 1
            
        # Estimate batch size based on remaining memory
        per_sample_overhead = 1024 * 1024  # 1MB per sample overhead
        batch_size = max(1, int(remaining_memory / per_sample_overhead))
        
        # Cap at reasonable maximum
        return min(batch_size, 1024)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareProfile":
        """Create HardwareProfile from dictionary"""
        data["type"] = HardwareType(data.get("type", "cpu"))
        return cls(**data)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert profile to dictionary"""
        return {
            "name": self.name,
            "type": self.type.value,
            "vendor": self.vendor,
            "compute_units": self.compute_units,
            "memory_gb": self.memory_gb,
            "max_frequency_ghz": self.max_frequency_ghz,
            "tensor_cores": self.tensor_cores,
            "precision": self.precision,
            "ops_per_cycle": self.ops_per_cycle,
            "cache_mb": self.cache_mb,
            "flops_peak": self.flops_peak,
            "memory_bandwidth_gb_s": self.memory_bandwidth_gb_s,
        }


class HardwareProfiler:
    """
    Hardware profiler for detecting and characterizing system hardware.
    """
    
    @staticmethod
    def detect_gpu() -> Optional[HardwareProfile]:
        """Detect and create profile for GPU if available"""
        try:
            if torch.cuda.is_available():
                gpu = GPUtil.getFirstAvailable(order="memory", limit=1)[0]
                gpu_info = GPUtil.getGPUs()[gpu]
                
                name = gpu_info.name
                memory_gb = gpu_info.memoryTotal / 1024
                
                # Determine vendor and tensor core support
                vendor = "nvidia" if "nvidia" in name.lower() else "unknown"
                tensor_cores = any(tc in name for tc in ["T4", "A100", "V100", "3090", "4090", "A40", "L40"])
                
                # Estimate compute units
                compute_units = gpu_info.multiProcessorCount
                
                # Get max frequency (approximate)
                max_freq = 1.0  # Default
                if hasattr(gpu_info, "clock"):
                    max_freq = gpu_info.clock / 1000
                
                # Determine supported precision
                precision = ["fp32"]
                if torch.cuda.is_bf16_supported():
                    precision.append("bf16")
                precision.append("fp16")
                if tensor_cores:
                    precision.append("tf32")
                
                return HardwareProfile(
                    name=name,
                    type=HardwareType.GPU,
                    vendor=vendor,
                    compute_units=compute_units,
                    memory_gb=memory_gb,
                    max_frequency_ghz=max_freq,
                    tensor_cores=tensor_cores,
                    precision=precision,
                    memory_bandwidth_gb_s=900,  # Approximate for modern GPUs
                    flops_peak=gpu_info.tflops * 1e12 if hasattr(gpu_info, "tflops") else 0,
                )
        except Exception as e:
            print(f"GPU detection failed: {e}")
        return None
    
    @staticmethod
    def detect_cpu() -> HardwareProfile:
        """Detect and create profile for CPU"""
        cpu_count = psutil.cpu_count(logical=False)
        physical_cores = psutil.cpu_count(logical=True)
        frequency = psutil.cpu_freq()
        max_freq_ghz = frequency.max / 1000 if frequency else 2.0
        
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        
        return HardwareProfile(
            name=f"CPU {physical_cores}-core",
            type=HardwareType.CPU,
            vendor="intel" if "intel" in cpu_info() else "amd",
            compute_units=cpu_count,
            memory_gb=memory_gb,
            max_frequency_ghz=max_freq_ghz,
            precision=["fp32", "fp16"],
            ops_per_cycle=16,  # AVX-512 can handle 16 FP32 ops/cycle
            cache_mb=32.0,  # Approximate L2/L3 cache
        )
    
    @staticmethod
    def get_current_profile() -> HardwareProfile:
        """Get the best available hardware profile for current system"""
        gpu_profile = HardwareProfiler.detect_gpu()
        if gpu_profile is not None:
            return gpu_profile
        return HardwareProfiler.detect_cpu()
    
    @staticmethod
    def load_from_yaml(path: str) -> Dict[str, HardwareProfile]:
        """Load hardware profiles from YAML file"""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        profiles = {}
        for name, profile_data in data.get("hardware_profiles", {}).items():
            profiles[name] = HardwareProfile.from_dict(profile_data)
        return profiles
    
    @staticmethod
    def create_edge_profiles() -> Dict[str, HardwareProfile]:
        """Create profiles for common edge devices"""
        return {
            "jetson_nano": HardwareProfile(
                name="Jetson Nano",
                type=HardwareType.EDGE,
                vendor="nvidia",
                compute_units=4,
                memory_gb=4,
                max_frequency_ghz=1.4,
                tensor_cores=False,
                precision=["fp32", "fp16"],
                ops_per_cycle=8,
                memory_bandwidth_gb_s=25.6,
            ),
            "jetson_xavier": HardwareProfile(
                name="Jetson Xavier NX",
                type=HardwareType.EDGE,
                vendor="nvidia",
                compute_units=6,
                memory_gb=8,
                max_frequency_ghz=1.9,
                tensor_cores=True,
                precision=["fp32", "fp16"],
                ops_per_cycle=16,
                memory_bandwidth_gb_s=51.2,
            ),
            "coral_tpu": HardwareProfile(
                name="Google Coral TPU",
                type=HardwareType.TPU,
                vendor="google",
                compute_units=1,
                memory_gb=8,
                precision=["int8"],
                ops_per_watt=4e9,
            ),
        }


def get_profile(name: str, profiles: Optional[Dict[str, HardwareProfile]] = None) -> Optional[HardwareProfile]:
    """
    Get a hardware profile by name.
    
    Args:
        name: Name of the profile to retrieve
        profiles: Optional dictionary of profiles to search
        
    Returns:
        HardwareProfile if found, None otherwise
    """
    if profiles is None:
        profiler = HardwareProfiler()
        profiles = profiler.load_from_yaml("configs/hardware_profiles.yaml")
    
    return profiles.get(name)


def cpu_info() -> str:
    """Get CPU model name"""
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if "model name" in line or "Model" in line:
                    return line.split(":")[1].strip()
    except:
        pass
    return "Unknown CPU"

