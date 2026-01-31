"""
Recommendation engine for suggesting optimal hardware and configurations.
"""

from typing import Dict, List, Any, Optional, Tuple
import logging
from dataclasses import dataclass
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class HardwareRecommendation:
    """Recommendation for hardware deployment."""
    hardware_target: str
    confidence_score: float
    estimated_latency_ms: float
    estimated_throughput: float
    estimated_power_watts: float
    cost_performance_ratio: float
    reasoning: List[str]


@dataclass
class OptimizationRecommendation:
    """Recommendation for model optimizations."""
    quantization: str
    batch_size: int
    thread_count: int
    fusion_enabled: bool
    async_execution: bool
    estimated_improvements: Dict[str, float]
    confidence_score: float


@dataclass
class DeploymentRecommendation:
    """Complete deployment recommendation."""
    hardware: HardwareRecommendation
    optimization: OptimizationRecommendation
    overall_score: float
    deployment_plan: List[str]


class RecommendationEngine:
    """Engine for generating deployment and optimization recommendations."""

    def __init__(self, hardware_registry, profiling_engine, optimization_engine):
        self.hardware_registry = hardware_registry
        self.profiling_engine = profiling_engine
        self.optimization_engine = optimization_engine

    def generate_recommendations(self, model_data: Dict[str, Any],
                               target_hardware: List[str] = None) -> DeploymentRecommendation:
        """
        Generate comprehensive deployment recommendations.

        Args:
            model_data: Model information from ingestor
            target_hardware: List of hardware targets to consider

        Returns:
            Complete deployment recommendation
        """
        # Get available hardware targets
        if target_hardware is None:
            target_hardware = self.hardware_registry.list_targets()

        # Evaluate each hardware target
        hardware_recommendations = []
        for hw_target in target_hardware:
            hw_rec = self._evaluate_hardware_target(model_data, hw_target)
            if hw_rec:
                hardware_recommendations.append(hw_rec)

        # Select best hardware
        if not hardware_recommendations:
            raise ValueError("No valid hardware recommendations generated")

        best_hardware = max(hardware_recommendations,
                          key=lambda x: x.confidence_score * x.cost_performance_ratio)

        # Generate optimization recommendations for best hardware
        optimization_rec = self._generate_optimization_recommendations(
            model_data, best_hardware.hardware_target
        )

        # Calculate overall score
        overall_score = self._calculate_overall_score(best_hardware, optimization_rec)

        # Generate deployment plan
        deployment_plan = self._generate_deployment_plan(best_hardware, optimization_rec)

        return DeploymentRecommendation(
            hardware=best_hardware,
            optimization=optimization_rec,
            overall_score=overall_score,
            deployment_plan=deployment_plan
        )

    def _evaluate_hardware_target(self, model_data: Dict[str, Any],
                                hardware_target: str) -> Optional[HardwareRecommendation]:
        """Evaluate a specific hardware target for the model."""
        try:
            hw_target = self.hardware_registry.get_target(hardware_target)
            if not hw_target:
                return None

            # Profile model on this hardware (simplified)
            profiling_result = self.profiling_engine.profile_model(
                model_data, hw_target, run_dynamic=False
            )

            # Estimate performance metrics
            estimated_metrics = self._estimate_hardware_performance(
                profiling_result, hw_target
            )

            # Calculate confidence score based on model-hardware compatibility
            confidence_score = self._calculate_hardware_confidence(
                model_data, profiling_result, hw_target
            )

            # Calculate cost-performance ratio
            cost_perf_ratio = self._calculate_cost_performance_ratio(
                estimated_metrics, hw_target
            )

            # Generate reasoning
            reasoning = self._generate_hardware_reasoning(
                model_data, profiling_result, hw_target, estimated_metrics
            )

            return HardwareRecommendation(
                hardware_target=hardware_target,
                confidence_score=confidence_score,
                estimated_latency_ms=estimated_metrics['latency'],
                estimated_throughput=estimated_metrics['throughput'],
                estimated_power_watts=estimated_metrics['power'],
                cost_performance_ratio=cost_perf_ratio,
                reasoning=reasoning
            )

        except Exception as e:
            logger.warning(f"Failed to evaluate hardware {hardware_target}: {e}")
            return None

    def _estimate_hardware_performance(self, profiling_result, hw_target) -> Dict[str, float]:
        """Estimate performance metrics for hardware target."""
        static_analysis = profiling_result.static_analysis

        # Base performance estimates
        base_latency = 100.0  # ms
        base_throughput = 10.0  # samples/sec
        base_power = 50.0  # W

        # Adjust based on hardware capabilities
        flops_ratio = min(hw_target.compute.flops / 1e10, 10.0)  # Normalize
        memory_ratio = min(hw_target.memory.dram / 8, 2.0) if hw_target.memory.dram else 1.0
        bandwidth_ratio = hw_target.bandwidth / 50.0  # Normalize to typical CPU bandwidth

        # Adjust based on model characteristics
        if static_analysis.bottleneck_type.name == 'COMPUTE_BOUND':
            latency_multiplier = 1.0 / flops_ratio
            throughput_multiplier = flops_ratio
        elif static_analysis.bottleneck_type.name == 'MEMORY_BOUND':
            latency_multiplier = 1.0 / bandwidth_ratio
            throughput_multiplier = bandwidth_ratio
        else:
            latency_multiplier = 1.0 / (flops_ratio * 0.5 + bandwidth_ratio * 0.5)
            throughput_multiplier = (flops_ratio * 0.5 + bandwidth_ratio * 0.5)

        # Hardware-specific adjustments
        if 'gpu' in hw_target.name:
            latency_multiplier *= 0.5
            throughput_multiplier *= 2.0
            power_multiplier = 1.5
        elif 'tpu' in hw_target.name:
            latency_multiplier *= 0.3
            throughput_multiplier *= 3.0
            power_multiplier = 1.2
        elif 'edge' in hw_target.name:
            latency_multiplier *= 1.2
            throughput_multiplier *= 0.8
            power_multiplier = 0.5
        else:
            power_multiplier = 1.0

        return {
            'latency': base_latency * latency_multiplier,
            'throughput': base_throughput * throughput_multiplier,
            'power': base_power * power_multiplier
        }

    def _calculate_hardware_confidence(self, model_data: Dict[str, Any],
                                     profiling_result, hw_target) -> float:
        """Calculate confidence score for hardware recommendation."""
        confidence = 0.5  # Base confidence

        static_analysis = profiling_result.static_analysis

        # Model size compatibility
        model_params = model_data['metadata'].get('parameters', 0)
        memory_mb = static_analysis.memory_footprint

        # Check if model fits in hardware memory
        available_memory = (hw_target.memory.dram or 0) * 1024  # Convert GB to MB
        if available_memory > 0 and memory_mb <= available_memory * 0.8:  # 80% utilization
            confidence += 0.2
        elif memory_mb > available_memory:
            confidence -= 0.3

        # Precision support
        model_precision = 'fp32'  # Assume FP32 by default
        if model_precision in [p.value for p in hw_target.compute.supported_precisions]:
            confidence += 0.1

        # Compute capability match
        if static_analysis.bottleneck_type.name == 'COMPUTE_BOUND':
            if hw_target.compute.flops > 1e10:  # High compute capability
                confidence += 0.2
        elif static_analysis.bottleneck_type.name == 'MEMORY_BOUND':
            if hw_target.bandwidth > 50:  # High bandwidth
                confidence += 0.2

        return max(0.0, min(1.0, confidence))

    def _calculate_cost_performance_ratio(self, metrics: Dict[str, float],
                                        hw_target) -> float:
        """Calculate cost-performance ratio."""
        # Simplified cost model - in practice, this would use actual pricing
        base_cost_per_hour = {
            'x86_cpu': 0.1,
            'arm_cpu': 0.08,
            'nvidia_gpu': 1.0,
            'amd_gpu': 0.9,
            'apple_ne': 0.05,
            'edge_npu': 0.02,
            'tpu_like': 2.0
        }.get(hw_target.name, 0.1)

        # Performance score (higher is better)
        perf_score = metrics['throughput'] / metrics['latency']

        # Cost-performance ratio (higher is better)
        if perf_score > 0:
            return perf_score / base_cost_per_hour
        return 0.0

    def _generate_hardware_reasoning(self, model_data: Dict[str, Any],
                                   profiling_result, hw_target,
                                   metrics: Dict[str, float]) -> List[str]:
        """Generate reasoning for hardware recommendation."""
        reasoning = []
        static_analysis = profiling_result.static_analysis

        reasoning.append(f"Hardware: {hw_target.name}")
        reasoning.append(f"Bottleneck type: {static_analysis.bottleneck_type.value}")

        if static_analysis.bottleneck_type.name == 'COMPUTE_BOUND':
            reasoning.append("Model is compute-bound, recommending high-FLOPS hardware")
        elif static_analysis.bottleneck_type.name == 'MEMORY_BOUND':
            reasoning.append("Model is memory-bound, recommending high-bandwidth hardware")

        reasoning.append(f"Estimated latency: {metrics['latency']:.1f}ms")
        reasoning.append(f"Estimated throughput: {metrics['throughput']:.1f} samples/sec")

        return reasoning

    def _generate_optimization_recommendations(self, model_data: Dict[str, Any],
                                             hardware_target: str) -> OptimizationRecommendation:
        """Generate optimization recommendations for selected hardware."""
        hw_target = self.hardware_registry.get_target(hardware_target)

        # Default recommendations
        quantization = 'none'
        batch_size = 1
        thread_count = 4
        fusion_enabled = True
        async_execution = False

        # Adjust based on hardware
        if 'gpu' in hardware_target or 'tpu' in hardware_target:
            quantization = 'fp16'
            batch_size = 16
            async_execution = True
        elif 'edge' in hardware_target:
            quantization = 'int8'
            batch_size = 1
            thread_count = 1
        elif 'cpu' in hardware_target:
            quantization = 'int8'
            batch_size = 4
            thread_count = min(thread_count, 8)

        # Estimate improvements
        estimated_improvements = self._estimate_optimization_improvements(
            quantization, batch_size, fusion_enabled, async_execution
        )

        # Calculate confidence
        confidence_score = 0.8  # High confidence for rule-based recommendations

        return OptimizationRecommendation(
            quantization=quantization,
            batch_size=batch_size,
            thread_count=thread_count,
            fusion_enabled=fusion_enabled,
            async_execution=async_execution,
            estimated_improvements=estimated_improvements,
            confidence_score=confidence_score
        )

    def _estimate_optimization_improvements(self, quantization: str, batch_size: int,
                                          fusion: bool, async_exec: bool) -> Dict[str, float]:
        """Estimate performance improvements from optimizations."""
        improvements = {
            'latency_reduction': 0.0,
            'throughput_increase': 0.0,
            'power_reduction': 0.0
        }

        # Quantization effects
        if quantization == 'fp16':
            improvements['latency_reduction'] += 0.2
            improvements['throughput_increase'] += 0.3
            improvements['power_reduction'] += 0.15
        elif quantization == 'int8':
            improvements['latency_reduction'] += 0.4
            improvements['throughput_increase'] += 0.5
            improvements['power_reduction'] += 0.3

        # Batch size effects
        if batch_size > 1:
            batch_multiplier = min(batch_size * 0.1, 1.0)
            improvements['throughput_increase'] += batch_multiplier

        # Fusion effects
        if fusion:
            improvements['latency_reduction'] += 0.1
            improvements['throughput_increase'] += 0.1

        # Async execution effects
        if async_exec:
            improvements['throughput_increase'] += 0.2

        return improvements

    def _calculate_overall_score(self, hardware_rec: HardwareRecommendation,
                               optimization_rec: OptimizationRecommendation) -> float:
        """Calculate overall deployment score."""
        # Weighted combination of hardware and optimization scores
        hw_weight = 0.6
        opt_weight = 0.4

        hw_score = hardware_rec.confidence_score * hardware_rec.cost_performance_ratio
        opt_score = optimization_rec.confidence_score

        return hw_weight * hw_score + opt_weight * opt_score

    def _generate_deployment_plan(self, hardware_rec: HardwareRecommendation,
                                optimization_rec: OptimizationRecommendation) -> List[str]:
        """Generate step-by-step deployment plan."""
        plan = []

        plan.append(f"1. Select hardware: {hardware_rec.hardware_target}")
        plan.append(f"2. Apply quantization: {optimization_rec.quantization}")
        plan.append(f"3. Set batch size: {optimization_rec.batch_size}")
        plan.append(f"4. Configure threads: {optimization_rec.thread_count}")

        if optimization_rec.fusion_enabled:
            plan.append("5. Enable operator fusion")
        else:
            plan.append("5. Disable operator fusion")

        if optimization_rec.async_execution:
            plan.append("6. Enable asynchronous execution")
        else:
            plan.append("6. Disable asynchronous execution")

        plan.append("7. Compile model for target hardware")
        plan.append("8. Deploy and monitor performance")

        return plan
