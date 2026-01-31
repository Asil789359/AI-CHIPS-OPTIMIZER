"""
Hardware abstraction classes for different chip architectures.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum


class Precision(Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"
    INT4 = "int4"


@dataclass
class MemoryHierarchy:
    l1_cache: Optional[int] = None  # KB
    l2_cache: Optional[int] = None  # KB
    l3_cache: Optional[int] = None  # MB
    hbm: Optional[int] = None  # GB
    dram: Optional[int] = None  # GB


@dataclass
class ComputeCapabilities:
    flops: float  # GFLOPS
    tops: float  # TOPS
    vector_width: int
    supported_precisions: List[Precision]


@dataclass
class HardwareTarget:
    name: str
    compute: ComputeCapabilities
    memory: MemoryHierarchy
    bandwidth: float  # GB/s
    power_efficiency: float  # GFLOPS/W
    latency_penalty: float  # microseconds


class HardwareRegistry:
    """Registry for hardware targets."""

    def __init__(self):
        self.targets: Dict[str, HardwareTarget] = {}
        self._initialize_default_targets()

    def _initialize_default_targets(self):
        """Initialize default hardware targets."""
        # x86 CPU
        self.targets['x86_cpu'] = HardwareTarget(
            name='x86_cpu',
            compute=ComputeCapabilities(
                flops=100.0,  # Example values
                tops=50.0,
                vector_width=256,
                supported_precisions=[Precision.FP32, Precision.FP16, Precision.INT8]
            ),
            memory=MemoryHierarchy(
                l1_cache=32,
                l2_cache=256,
                l3_cache=8,
                dram=16
            ),
            bandwidth=50.0,
            power_efficiency=10.0,
            latency_penalty=10.0
        )

        # ARM CPU
        self.targets['arm_cpu'] = HardwareTarget(
            name='arm_cpu',
            compute=ComputeCapabilities(
                flops=80.0,
                tops=40.0,
                vector_width=128,
                supported_precisions=[Precision.FP32, Precision.FP16, Precision.INT8]
            ),
            memory=MemoryHierarchy(
                l1_cache=64,
                l2_cache=512,
                dram=8
            ),
            bandwidth=25.0,
            power_efficiency=15.0,
            latency_penalty=15.0
        )

        # NVIDIA GPU
        self.targets['nvidia_gpu'] = HardwareTarget(
            name='nvidia_gpu',
            compute=ComputeCapabilities(
                flops=15000.0,
                tops=7500.0,
                vector_width=32,
                supported_precisions=[Precision.FP32, Precision.FP16, Precision.INT8, Precision.INT4]
            ),
            memory=MemoryHierarchy(
                l1_cache=128,
                l2_cache=4096,
                hbm=24,
                dram=0
            ),
            bandwidth=900.0,
            power_efficiency=50.0,
            latency_penalty=1.0
        )

        # AMD GPU
        self.targets['amd_gpu'] = HardwareTarget(
            name='amd_gpu',
            compute=ComputeCapabilities(
                flops=13000.0,
                tops=6500.0,
                vector_width=32,
                supported_precisions=[Precision.FP32, Precision.FP16, Precision.INT8, Precision.INT4]
            ),
            memory=MemoryHierarchy(
                l1_cache=128,
                l2_cache=2048,
                hbm=16,
                dram=0
            ),
            bandwidth=800.0,
            power_efficiency=45.0,
            latency_penalty=1.5
        )

        # Apple Neural Engine
        self.targets['apple_ne'] = HardwareTarget(
            name='apple_ne',
            compute=ComputeCapabilities(
                flops=1000.0,
                tops=500.0,
                vector_width=16,
                supported_precisions=[Precision.FP32, Precision.FP16, Precision.INT8]
            ),
            memory=MemoryHierarchy(
                l1_cache=8,
                l2_cache=128,
                dram=4
            ),
            bandwidth=50.0,
            power_efficiency=100.0,
            latency_penalty=5.0
        )

        # Edge NPU
        self.targets['edge_npu'] = HardwareTarget(
            name='edge_npu',
            compute=ComputeCapabilities(
                flops=500.0,
                tops=250.0,
                vector_width=8,
                supported_precisions=[Precision.FP16, Precision.INT8, Precision.INT4]
            ),
            memory=MemoryHierarchy(
                l1_cache=4,
                l2_cache=64,
                dram=2
            ),
            bandwidth=20.0,
            power_efficiency=200.0,
            latency_penalty=8.0
        )

        # TPU-like accelerator
        self.targets['tpu_like'] = HardwareTarget(
            name='tpu_like',
            compute=ComputeCapabilities(
                flops=20000.0,
                tops=10000.0,
                vector_width=32,
                supported_precisions=[Precision.FP32, Precision.FP16, Precision.INT8, Precision.INT4]
            ),
            memory=MemoryHierarchy(
                l1_cache=256,
                l2_cache=8192,
                hbm=32,
                dram=0
            ),
            bandwidth=1200.0,
            power_efficiency=60.0,
            latency_penalty=0.5
        )

    def get_target(self, name: str) -> Optional[HardwareTarget]:
        """Get hardware target by name."""
        return self.targets.get(name)

    def list_targets(self) -> List[str]:
        """List all available hardware targets."""
        return list(self.targets.keys())

    def add_target(self, target: HardwareTarget):
        """Add a custom hardware target."""
        self.targets[target.name] = target
