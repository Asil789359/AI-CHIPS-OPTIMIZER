"""
Profiling engine for static and dynamic analysis of AI models.
"""

import time
import torch
import onnx
import onnxruntime as ort
import psutil
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class BottleneckType(Enum):
    COMPUTE_BOUND = "compute_bound"
    MEMORY_BOUND = "memory_bound"
    LATENCY_BOUND = "latency_bound"


@dataclass
class StaticAnalysis:
    """Results from static model analysis."""
    total_flops: float
    memory_footprint: float  # MB
    compute_intensity: float  # FLOPs/byte
    operator_breakdown: Dict[str, float]  # op_type -> flops
    bottleneck_type: BottleneckType


@dataclass
class DynamicProfile:
    """Results from dynamic profiling."""
    average_latency: float  # ms
    throughput: float  # samples/sec
    memory_usage_peak: float  # MB
    cache_misses: Optional[int] = None
    operator_latencies: Dict[str, float] = None


@dataclass
class ProfilingResult:
    """Complete profiling results."""
    static_analysis: StaticAnalysis
    dynamic_profile: Optional[DynamicProfile] = None


class FLOPsEstimator:
    """Estimates FLOPs for different operations."""

    @staticmethod
    def estimate_pytorch_flops(model: torch.nn.Module, input_shape: Tuple[int, ...]) -> Dict[str, Any]:
        """Estimate FLOPs for PyTorch model."""
        total_flops = 0
        operator_flops = {}

        def flops_hook(module, input, output):
            nonlocal total_flops
            flops = FLOPsEstimator._estimate_module_flops(module, input, output)
            total_flops += flops
            op_name = type(module).__name__
            operator_flops[op_name] = operator_flops.get(op_name, 0) + flops

        # Register hooks
        hooks = []
        for module in model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear, torch.nn.BatchNorm2d)):
                hooks.append(module.register_forward_hook(flops_hook))

        # Run forward pass with dummy input
        dummy_input = torch.randn(input_shape)
        with torch.no_grad():
            model(dummy_input)

        # Remove hooks
        for hook in hooks:
            hook.remove()

        return {
            'total_flops': total_flops,
            'operator_flops': operator_flops
        }

    @staticmethod
    def _estimate_module_flops(module, input, output) -> float:
        """Estimate FLOPs for a specific module."""
        if isinstance(module, torch.nn.Conv2d):
            return FLOPsEstimator._estimate_conv2d_flops(module, input[0])
        elif isinstance(module, torch.nn.Linear):
            return FLOPsEstimator._estimate_linear_flops(module, input[0])
        elif isinstance(module, torch.nn.BatchNorm2d):
            return FLOPsEstimator._estimate_batchnorm_flops(module, input[0])
        return 0

    @staticmethod
    def _estimate_conv2d_flops(conv: torch.nn.Conv2d, input_tensor: torch.Tensor) -> float:
        """Estimate FLOPs for Conv2d layer."""
        # FLOPs = 2 * input_channels * output_channels * kernel_h * kernel_w * output_h * output_w / groups
        batch_size, in_channels, in_h, in_w = input_tensor.shape
        out_channels, _, kh, kw = conv.weight.shape

        out_h = (in_h + 2 * conv.padding[0] - conv.dilation[0] * (kh - 1) - 1) // conv.stride[0] + 1
        out_w = (in_w + 2 * conv.padding[1] - conv.dilation[1] * (kw - 1) - 1) // conv.stride[1] + 1

        flops_per_instance = 2 * in_channels * out_channels * kh * kw * out_h * out_w // conv.groups
        return flops_per_instance * batch_size

    @staticmethod
    def _estimate_linear_flops(linear: torch.nn.Linear, input_tensor: torch.Tensor) -> float:
        """Estimate FLOPs for Linear layer."""
        # FLOPs = 2 * in_features * out_features * batch_size
        batch_size = input_tensor.shape[0] if len(input_tensor.shape) > 1 else 1
        return 2 * linear.in_features * linear.out_features * batch_size

    @staticmethod
    def _estimate_batchnorm_flops(bn: torch.nn.BatchNorm2d, input_tensor: torch.Tensor) -> float:
        """Estimate FLOPs for BatchNorm2d layer."""
        # BatchNorm has minimal FLOPs: 4 operations per element (mean, var, scale, shift)
        return 4 * input_tensor.numel()

    @staticmethod
    def estimate_onnx_flops(model: onnx.ModelProto) -> Dict[str, Any]:
        """Estimate FLOPs for ONNX model."""
        total_flops = 0
        operator_flops = {}

        for node in model.graph.node:
            op_type = node.op_type
            flops = FLOPsEstimator._estimate_onnx_op_flops(node)
            total_flops += flops
            operator_flops[op_type] = operator_flops.get(op_type, 0) + flops

        return {
            'total_flops': total_flops,
            'operator_flops': operator_flops
        }

    @staticmethod
    def _estimate_onnx_op_flops(node: onnx.NodeProto) -> float:
        """Estimate FLOPs for ONNX operation."""
        # Simplified estimation - in practice, this would parse tensor shapes
        op_type = node.op_type

        if op_type == 'Conv':
            # Rough estimate for convolution
            return 1e8  # Placeholder
        elif op_type == 'Gemm':
            # Matrix multiplication
            return 1e7  # Placeholder
        elif op_type in ['Add', 'Mul', 'Sub', 'Div']:
            # Element-wise operations
            return 1e5  # Placeholder

        return 0


class MemoryEstimator:
    """Estimates memory usage for models."""

    @staticmethod
    def estimate_memory_footprint(model: Any, format: str) -> float:
        """Estimate memory footprint in MB."""
        if format == 'pytorch':
            return MemoryEstimator._estimate_pytorch_memory(model)
        elif format == 'onnx':
            return MemoryEstimator._estimate_onnx_memory(model)
        return 0

    @staticmethod
    def _estimate_pytorch_memory(model: torch.nn.Module) -> float:
        """Estimate memory for PyTorch model (assuming FP32)."""
        param_memory = 0
        for param in model.parameters():
            param_memory += param.numel() * 4  # 4 bytes per FP32

        # Add buffer memory
        buffer_memory = 0
        for buffer in model.buffers():
            buffer_memory += buffer.numel() * 4

        # Convert to MB
        return (param_memory + buffer_memory) / (1024 * 1024)

    @staticmethod
    def _estimate_onnx_memory(model: onnx.ModelProto) -> float:
        """Estimate memory for ONNX model."""
        total_params = 0
        for init in model.graph.initializer:
            total_params += onnx.numpy_helper.to_array(init).size

        # Assuming FP32
        return (total_params * 4) / (1024 * 1024)


class ProfilingEngine:
    """Main profiling engine for static and dynamic analysis."""

    def __init__(self):
        self.flops_estimator = FLOPsEstimator()
        self.memory_estimator = MemoryEstimator()

    def profile_model(self, model_data: Dict[str, Any], hardware_target,
                     run_dynamic: bool = True) -> ProfilingResult:
        """
        Profile model for given hardware target.

        Args:
            model_data: Model data from ingestor
            hardware_target: Hardware target object
            run_dynamic: Whether to run dynamic profiling

        Returns:
            ProfilingResult with static and dynamic analysis
        """
        model = model_data['model']
        format = model_data['format']

        # Static analysis
        static_analysis = self._static_analysis(model, format, hardware_target)

        # Dynamic profiling (optional)
        dynamic_profile = None
        if run_dynamic:
            try:
                dynamic_profile = self._dynamic_profiling(model, format, hardware_target)
            except Exception as e:
                logger.warning(f"Dynamic profiling failed: {e}")

        return ProfilingResult(
            static_analysis=static_analysis,
            dynamic_profile=dynamic_profile
        )

    def _static_analysis(self, model: Any, format: str, hardware_target) -> StaticAnalysis:
        """Perform static analysis of the model."""
        # Estimate FLOPs
        if format == 'pytorch':
            flops_result = self.flops_estimator.estimate_pytorch_flops(
                model, (1, 3, 224, 224)  # Default input shape - should be configurable
            )
        elif format == 'onnx':
            flops_result = self.flops_estimator.estimate_onnx_flops(model)
        else:
            flops_result = {'total_flops': 0, 'operator_flops': {}}

        total_flops = flops_result['total_flops']
        operator_flops = flops_result['operator_flops']

        # Estimate memory footprint
        memory_footprint = self.memory_estimator.estimate_memory_footprint(model, format)

        # Calculate compute intensity
        compute_intensity = total_flops / (memory_footprint * 1024 * 1024) if memory_footprint > 0 else 0

        # Determine bottleneck type
        bottleneck_type = self._determine_bottleneck(
            total_flops, memory_footprint, hardware_target
        )

        return StaticAnalysis(
            total_flops=total_flops,
            memory_footprint=memory_footprint,
            compute_intensity=compute_intensity,
            operator_breakdown=operator_flops,
            bottleneck_type=bottleneck_type
        )

    def _dynamic_profiling(self, model: Any, format: str, hardware_target) -> DynamicProfile:
        """Perform dynamic profiling by running the model."""
        latencies = []
        memory_usages = []

        # Run multiple inferences
        num_runs = 10

        for i in range(num_runs):
            start_time = time.time()
            start_memory = psutil.virtual_memory().used

            # Run inference
            self._run_inference(model, format)

            end_time = time.time()
            end_memory = psutil.virtual_memory().used

            latencies.append((end_time - start_time) * 1000)  # Convert to ms
            memory_usages.append((end_memory - start_memory) / (1024 * 1024))  # Convert to MB

        average_latency = np.mean(latencies)
        throughput = 1000 / average_latency if average_latency > 0 else 0
        memory_usage_peak = np.max(memory_usages)

        return DynamicProfile(
            average_latency=average_latency,
            throughput=throughput,
            memory_usage_peak=memory_usage_peak
        )

    def _run_inference(self, model: Any, format: str):
        """Run a single inference pass."""
        if format == 'pytorch':
            dummy_input = torch.randn(1, 3, 224, 224)
            with torch.no_grad():
                model(dummy_input)
        elif format == 'onnx':
            # Use ONNX Runtime for inference
            ort_session = ort.InferenceSession(model.SerializeToString())
            dummy_input = {ort_session.get_inputs()[0].name: np.random.randn(1, 3, 224, 224).astype(np.float32)}
            ort_session.run(None, dummy_input)

    def _determine_bottleneck(self, flops: float, memory_mb: float,
                            hardware_target) -> BottleneckType:
        """Determine the bottleneck type based on model and hardware characteristics."""
        # Calculate arithmetic intensity
        memory_bytes = memory_mb * 1024 * 1024
        arithmetic_intensity = flops / memory_bytes if memory_bytes > 0 else 0

        # Hardware characteristics
        peak_flops = hardware_target.compute.flops
        peak_bandwidth = hardware_target.bandwidth * 1e9  # Convert GB/s to B/s

        # Roofline model
        ridge_point = peak_flops / peak_bandwidth

        if arithmetic_intensity > ridge_point:
            return BottleneckType.COMPUTE_BOUND
        else:
            return BottleneckType.MEMORY_BOUND
