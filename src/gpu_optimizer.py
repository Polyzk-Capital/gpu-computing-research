"""
GPU Computing Optimization Toolkit
Tools for analyzing and optimizing GPU workload performance
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class GPUConfig:
    """GPU configuration parameters"""
    name: str
    memory_gb: float
    compute_units: int
    clock_ghz: float
    
    @property
    def theoretical_tflops(self) -> float:
        """Calculate theoretical TFLOPS"""
        return self.compute_units * self.clock_ghz * 2 / 1000

class GPUOptimizer:
    """Main optimizer class for GPU workloads"""
    
    def __init__(self, config: GPUConfig):
        self.config = config
        
    def calculate_optimal_batch_size(
        self, 
        model_size_mb: float, 
        input_size_mb: float,
        max_memory_usage: float = 0.8
    ) -> int:
        """Calculate optimal batch size based on available memory"""
        available_memory = self.config.memory_gb * 1024 * max_memory_usage
        per_sample = model_size_mb + input_size_mb
        return int(available_memory / per_sample)
    
    def estimate_training_time(
        self,
        num_samples: int,
        batch_size: int,
        forward_time_ms: float,
        backward_multiplier: float = 2.0
    ) -> float:
        """Estimate training time in seconds"""
        num_batches = num_samples / batch_size
        time_per_batch = (forward_time_ms * (1 + backward_multiplier)) / 1000
        return num_batches * time_per_batch

# Example GPU configurations
NVIDIA_A100 = GPUConfig("NVIDIA A100", 80.0, 684, 1.41)
AMD_MI250X = GPUConfig("AMD MI250X", 128.0, 1408, 1.70)
