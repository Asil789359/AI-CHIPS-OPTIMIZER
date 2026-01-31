"""
Reinforcement Learning optimizer for automated performance tuning.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ActionType(Enum):
    SET_QUANTIZATION = "set_quantization"
    SET_BATCH_SIZE = "set_batch_size"
    ENABLE_FUSION = "enable_fusion"
    SET_THREAD_COUNT = "set_thread_count"
    ENABLE_ASYNC = "enable_async"


@dataclass
class RLState:
    """State representation for RL agent."""
    model_complexity: float  # FLOPs
    memory_usage: float  # MB
    current_latency: float  # ms
    hardware_type: str
    current_config: Dict[str, Any]

    def to_vector(self) -> np.ndarray:
        """Convert state to feature vector."""
        # Normalize and encode features
        complexity_norm = min(self.model_complexity / 1e10, 1.0)  # Normalize to [0,1]
        memory_norm = min(self.memory_usage / 4096, 1.0)  # Normalize to [0,1]
        latency_norm = min(self.current_latency / 1000, 1.0)  # Normalize to [0,1]

        # One-hot encode hardware type
        hardware_features = {
            'cpu': [1, 0, 0, 0, 0, 0, 0],
            'gpu': [0, 1, 0, 0, 0, 0, 0],
            'tpu': [0, 0, 1, 0, 0, 0, 0],
            'edge_npu': [0, 0, 0, 1, 0, 0, 0],
            'arm_cpu': [0, 0, 0, 0, 1, 0, 0],
            'amd_gpu': [0, 0, 0, 0, 0, 1, 0],
            'apple_ne': [0, 0, 0, 0, 0, 0, 1]
        }.get(self.hardware_type, [0, 0, 0, 0, 0, 0, 0])

        # Encode current config
        config_features = [
            1 if self.current_config.get('quantization', 'none') == 'fp16' else 0,
            1 if self.current_config.get('quantization', 'none') == 'int8' else 0,
            1 if self.current_config.get('fusion', False) else 0,
            self.current_config.get('batch_size', 1) / 64,  # Normalize
            self.current_config.get('thread_count', 1) / 16,  # Normalize
            1 if self.current_config.get('async_execution', False) else 0
        ]

        return np.array([complexity_norm, memory_norm, latency_norm] + hardware_features + config_features)


@dataclass
class RLAction:
    """Action representation for RL agent."""
    action_type: ActionType
    value: Any

    def to_index(self) -> int:
        """Convert action to discrete index for Q-learning."""
        base_index = list(ActionType).index(self.action_type) * 10

        if self.action_type == ActionType.SET_QUANTIZATION:
            value_map = {'none': 0, 'fp16': 1, 'int8': 2, 'mixed': 3}
            return base_index + value_map.get(self.value, 0)
        elif self.action_type == ActionType.SET_BATCH_SIZE:
            batch_sizes = [1, 2, 4, 8, 16, 32, 64]
            return base_index + min(batch_sizes.index(self.value) if self.value in batch_sizes else 0, 6)
        elif self.action_type == ActionType.ENABLE_FUSION:
            return base_index + (1 if self.value else 0)
        elif self.action_type == ActionType.SET_THREAD_COUNT:
            thread_counts = [1, 2, 4, 8, 16]
            return base_index + min(thread_counts.index(self.value) if self.value in thread_counts else 0, 4)
        elif self.action_type == ActionType.ENABLE_ASYNC:
            return base_index + (1 if self.value else 0)

        return base_index


class QLearningAgent:
    """Q-Learning agent for optimization decisions."""

    def __init__(self, state_dim: int = 16, action_dim: int = 50, learning_rate: float = 0.1,
                 discount_factor: float = 0.9, epsilon: float = 0.1):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon

        # Q-table: state -> action values
        self.q_table: Dict[str, np.ndarray] = {}

        # Experience replay buffer
        self.replay_buffer: List[Tuple[str, int, float, str]] = []
        self.buffer_size = 1000

    def get_state_key(self, state: RLState) -> str:
        """Convert state to hashable key."""
        state_vector = state.to_vector()
        # Discretize for Q-table
        discretized = np.round(state_vector * 10).astype(int)
        return str(discretized.tolist())

    def get_action(self, state: RLState, training: bool = True) -> RLAction:
        """Select action using epsilon-greedy policy."""
        state_key = self.get_state_key(state)

        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_dim)

        if training and np.random.random() < self.epsilon:
            # Random action
            action_idx = np.random.randint(self.action_dim)
        else:
            # Greedy action
            action_idx = np.argmax(self.q_table[state_key])

        # Convert index back to action
        return self._index_to_action(action_idx)

    def update_q_value(self, state: RLState, action: RLAction, reward: float, next_state: RLState):
        """Update Q-value using Q-learning update rule."""
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)
        action_idx = action.to_index()

        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_dim)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.action_dim)

        # Q-learning update
        current_q = self.q_table[state_key][action_idx]
        max_next_q = np.max(self.q_table[next_state_key])
        new_q = current_q + self.lr * (reward + self.gamma * max_next_q - current_q)

        self.q_table[state_key][action_idx] = new_q

        # Store experience
        self.replay_buffer.append((state_key, action_idx, reward, next_state_key))
        if len(self.replay_buffer) > self.buffer_size:
            self.replay_buffer.pop(0)

    def _index_to_action(self, index: int) -> RLAction:
        """Convert action index back to RLAction."""
        action_types = list(ActionType)
        type_idx = index // 10
        value_idx = index % 10

        if type_idx >= len(action_types):
            type_idx = 0

        action_type = action_types[type_idx]

        if action_type == ActionType.SET_QUANTIZATION:
            values = ['none', 'fp16', 'int8', 'mixed']
            value = values[min(value_idx, len(values) - 1)]
        elif action_type == ActionType.SET_BATCH_SIZE:
            values = [1, 2, 4, 8, 16, 32, 64]
            value = values[min(value_idx, len(values) - 1)]
        elif action_type == ActionType.ENABLE_FUSION:
            value = value_idx > 0
        elif action_type == ActionType.SET_THREAD_COUNT:
            values = [1, 2, 4, 8, 16]
            value = values[min(value_idx, len(values) - 1)]
        elif action_type == ActionType.ENABLE_ASYNC:
            value = value_idx > 0
        else:
            value = None

        return RLAction(action_type=action_type, value=value)


class RewardFunction:
    """Calculates rewards for RL agent."""

    def __init__(self):
        self.baseline_latency = None
        self.baseline_power = None

    def calculate_reward(self, current_metrics: Dict[str, float],
                        previous_metrics: Optional[Dict[str, float]] = None) -> float:
        """
        Calculate reward based on performance metrics.

        Reward components:
        - Latency improvement
        - Throughput improvement
        - Power efficiency improvement
        - Penalty for invalid configurations
        """
        reward = 0.0

        # Extract metrics
        latency = current_metrics.get('latency_ms', 0)
        throughput = current_metrics.get('throughput_samples_per_sec', 0)
        power = current_metrics.get('power_watts', 0)

        # Set baselines on first call
        if self.baseline_latency is None and latency > 0:
            self.baseline_latency = latency
            self.baseline_power = power

        if latency <= 0 or throughput <= 0:
            return -10.0  # Penalty for invalid configuration

        # Latency reward (negative because lower is better)
        if self.baseline_latency:
            latency_improvement = (self.baseline_latency - latency) / self.baseline_latency
            reward += latency_improvement * 5.0

        # Throughput reward (positive because higher is better)
        reward += np.log(throughput + 1) * 0.1

        # Power efficiency reward
        if power > 0:
            efficiency = throughput / power  # samples/sec per watt
            reward += np.log(efficiency + 1) * 0.05

        # Penalty for excessive power usage
        if power > 100:  # Arbitrary threshold
            reward -= 0.1

        return reward


class RLOptimizer:
    """Reinforcement Learning optimizer for automated performance tuning."""

    def __init__(self):
        self.agent = QLearningAgent()
        self.reward_function = RewardFunction()
        self.max_episodes = 100
        self.max_steps_per_episode = 20

    def optimize_configuration(self, model_data: Dict[str, Any],
                             profiling_result: Any,
                             hardware_target: str,
                             initial_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Use RL to find optimal configuration for model on hardware.

        Args:
            model_data: Model information
            profiling_result: Profiling results
            hardware_target: Target hardware
            initial_config: Starting configuration

        Returns:
            Optimized configuration
        """
        logger.info("Starting RL optimization...")

        best_config = initial_config.copy()
        best_reward = float('-inf')

        for episode in range(self.max_episodes):
            current_config = initial_config.copy()
            episode_reward = 0.0

            # Create initial state
            state = self._create_state(model_data, profiling_result, hardware_target, current_config)

            for step in range(self.max_steps_per_episode):
                # Select action
                action = self.agent.get_action(state, training=True)

                # Apply action to configuration
                new_config = self._apply_action(current_config, action)

                # Evaluate configuration (simulate or measure)
                metrics = self._evaluate_config(new_config, model_data, hardware_target)

                # Calculate reward
                reward = self.reward_function.calculate_reward(metrics)

                # Create next state
                next_state = self._create_state(model_data, profiling_result, hardware_target, new_config)

                # Update agent
                self.agent.update_q_value(state, action, reward, next_state)

                # Update tracking
                episode_reward += reward
                current_config = new_config
                state = next_state

                # Track best configuration
                if reward > best_reward:
                    best_reward = reward
                    best_config = new_config.copy()

                # Early stopping if good enough
                if reward > 5.0:  # Arbitrary threshold
                    break

            logger.debug(f"Episode {episode}: reward = {episode_reward:.3f}")

        logger.info(f"RL optimization complete. Best reward: {best_reward:.3f}")
        return best_config

    def _create_state(self, model_data: Dict[str, Any], profiling_result: Any,
                     hardware_target: str, config: Dict[str, Any]) -> RLState:
        """Create RL state from current information."""
        # Extract metrics from profiling result
        static_analysis = profiling_result.static_analysis
        dynamic_profile = profiling_result.dynamic_profile

        model_complexity = static_analysis.total_flops
        memory_usage = static_analysis.memory_footprint
        current_latency = dynamic_profile.average_latency if dynamic_profile else 100.0

        return RLState(
            model_complexity=model_complexity,
            memory_usage=memory_usage,
            current_latency=current_latency,
            hardware_type=hardware_target,
            current_config=config
        )

    def _apply_action(self, config: Dict[str, Any], action: RLAction) -> Dict[str, Any]:
        """Apply RL action to configuration."""
        new_config = config.copy()

        if action.action_type == ActionType.SET_QUANTIZATION:
            new_config['quantization'] = action.value
        elif action.action_type == ActionType.SET_BATCH_SIZE:
            new_config['batch_size'] = action.value
        elif action.action_type == ActionType.ENABLE_FUSION:
            new_config['fusion'] = action.value
        elif action.action_type == ActionType.SET_THREAD_COUNT:
            new_config['thread_count'] = action.value
        elif action.action_type == ActionType.ENABLE_ASYNC:
            new_config['async_execution'] = action.value

        return new_config

    def _evaluate_config(self, config: Dict[str, Any], model_data: Dict[str, Any],
                        hardware_target: str) -> Dict[str, float]:
        """Evaluate configuration performance (simplified simulation)."""
        # This is a simplified evaluation - in practice, this would run actual benchmarks
        base_latency = 100.0
        base_throughput = 10.0
        base_power = 50.0

        # Apply configuration effects
        latency_multiplier = 1.0
        throughput_multiplier = 1.0
        power_multiplier = 1.0

        # Quantization effects
        if config.get('quantization') == 'fp16':
            latency_multiplier *= 0.8
            throughput_multiplier *= 1.2
            power_multiplier *= 0.9
        elif config.get('quantization') == 'int8':
            latency_multiplier *= 0.6
            throughput_multiplier *= 1.5
            power_multiplier *= 0.7

        # Fusion effects
        if config.get('fusion', False):
            latency_multiplier *= 0.9
            throughput_multiplier *= 1.1

        # Batch size effects
        batch_size = config.get('batch_size', 1)
        if batch_size > 1:
            throughput_multiplier *= min(batch_size * 0.8, batch_size * 0.5)  # Diminishing returns

        # Hardware-specific adjustments
        if 'gpu' in hardware_target:
            latency_multiplier *= 0.5
            throughput_multiplier *= 2.0
        elif 'tpu' in hardware_target:
            latency_multiplier *= 0.3
            throughput_multiplier *= 3.0

        return {
            'latency_ms': base_latency * latency_multiplier,
            'throughput_samples_per_sec': base_throughput * throughput_multiplier,
            'power_watts': base_power * power_multiplier
        }
