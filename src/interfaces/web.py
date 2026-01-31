"""
Web dashboard for the AI Chip Performance Optimizer.
"""

from flask import Flask, render_template, request, jsonify
import json
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__,
            template_folder=str(Path(__file__).parent / 'templates'),
            static_folder=str(Path(__file__).parent / 'static'))

# Import core components (lazy import to avoid circular dependencies)
def get_components():
    """Get core components with lazy import."""
    try:
        from src.model_ingestion.ingestor import ModelIngestor
        from src.hardware_abstraction.hardware import HardwareRegistry
        from src.profiling_engine.profiler import ProfilingEngine
        from src.optimization_engine.optimizer import OptimizationEngine
        from src.recommendation_engine.recommender import RecommendationEngine

        return {
            'ingestor': ModelIngestor(),
            'hardware_registry': HardwareRegistry(),
            'profiling_engine': ProfilingEngine(),
            'optimization_engine': OptimizationEngine(),
            'recommendation_engine': RecommendationEngine(
                HardwareRegistry(), ProfilingEngine(), OptimizationEngine()
            )
        }
    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        return None


@app.route('/')
def index():
    """Main dashboard page."""
    return render_template('index.html')


@app.route('/api/targets')
def get_targets():
    """Get available hardware targets."""
    try:
        components = get_components()
        if not components:
            return jsonify({'error': 'Components not available'}), 500

        targets = components['hardware_registry'].list_targets()
        target_details = []

        for target in targets:
            hw = components['hardware_registry'].get_target(target)
            target_details.append({
                'name': target,
                'flops': hw.compute.flops / 1e9,  # GFLOPS
                'memory_gb': hw.memory.dram or 0,
                'bandwidth_gbs': hw.bandwidth,
                'power_efficiency': hw.power_efficiency
            })

        return jsonify({'targets': target_details})
    except Exception as e:
        logger.error(f"Failed to get targets: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/ingest', methods=['POST'])
def ingest_model():
    """Ingest and analyze a model."""
    try:
        data = request.get_json()
        model_path = data.get('model_path')
        format_type = data.get('format', 'auto')

        if not model_path or not os.path.exists(model_path):
            return jsonify({'error': 'Invalid model path'}), 400

        components = get_components()
        if not components:
            return jsonify({'error': 'Components not available'}), 500

        # Ingest model
        model_data = components['ingestor'].ingest_model(model_path, format=format_type)

        return jsonify({
            'success': True,
            'model_info': {
                'path': model_data['path'],
                'format': model_data['format'],
                'parameters': model_data['metadata']['parameters'],
                'memory_mb': model_data['metadata'].get('memory_mb', 0)
            }
        })
    except Exception as e:
        logger.error(f"Failed to ingest model: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/profile', methods=['POST'])
def profile_model():
    """Profile model on specified hardware."""
    try:
        data = request.get_json()
        model_path = data.get('model_path')
        targets = data.get('targets', [])
        format_type = data.get('format', 'auto')

        if not model_path or not targets:
            return jsonify({'error': 'Model path and targets required'}), 400

        components = get_components()
        if not components:
            return jsonify({'error': 'Components not available'}), 500

        # Ingest model
        model_data = components['ingestor'].ingest_model(model_path, format=format_type)

        # Profile on each target
        profiles = {}
        for target in targets:
            hw_target = components['hardware_registry'].get_target(target)
            if hw_target:
                profile_result = components['profiling_engine'].profile_model(
                    model_data, hw_target, run_dynamic=True
                )

                static = profile_result.static_analysis
                profiles[target] = {
                    'flops': static.total_flops / 1e9,  # GFLOPS
                    'memory_mb': static.memory_footprint,
                    'bottleneck': static.bottleneck_type.value,
                    'latency_ms': profile_result.dynamic_profile.average_latency if profile_result.dynamic_profile else None,
                    'throughput': profile_result.dynamic_profile.throughput if profile_result.dynamic_profile else None
                }

        return jsonify({
            'success': True,
            'profiles': profiles
        })
    except Exception as e:
        logger.error(f"Failed to profile model: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/optimize', methods=['POST'])
def optimize_model():
    """Generate optimization recommendations."""
    try:
        data = request.get_json()
        model_path = data.get('model_path')
        targets = data.get('targets', [])
        format_type = data.get('format', 'auto')

        if not model_path:
            return jsonify({'error': 'Model path required'}), 400

        components = get_components()
        if not components:
            return jsonify({'error': 'Components not available'}), 500

        # Ingest model
        model_data = components['ingestor'].ingest_model(model_path, format=format_type)

        # Generate recommendations
        recommendations = components['recommendation_engine'].generate_recommendations(
            model_data, targets if targets else None
        )

        return jsonify({
            'success': True,
            'recommendations': {
                'hardware': {
                    'target': recommendations.hardware.hardware_target,
                    'confidence': recommendations.hardware.confidence_score,
                    'latency_ms': recommendations.hardware.estimated_latency_ms,
                    'throughput': recommendations.hardware.estimated_throughput,
                    'power_watts': recommendations.hardware.estimated_power_watts,
                    'reasoning': recommendations.hardware.reasoning
                },
                'optimization': {
                    'quantization': recommendations.optimization.quantization,
                    'batch_size': recommendations.optimization.batch_size,
                    'thread_count': recommendations.optimization.thread_count,
                    'fusion_enabled': recommendations.optimization.fusion_enabled,
                    'async_execution': recommendations.optimization.async_execution,
                    'estimated_improvements': recommendations.optimization.estimated_improvements
                },
                'overall_score': recommendations.overall_score,
                'deployment_plan': recommendations.deployment_plan
            }
        })
    except Exception as e:
        logger.error(f"Failed to optimize model: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/benchmark', methods=['POST'])
def benchmark_model():
    """Benchmark model across hardware targets."""
    try:
        data = request.get_json()
        model_path = data.get('model_path')
        targets = data.get('targets', [])
        runs = data.get('runs', 5)
        format_type = data.get('format', 'auto')

        if not model_path or not targets:
            return jsonify({'error': 'Model path and targets required'}), 400

        components = get_components()
        if not components:
            return jsonify({'error': 'Components not available'}), 500

        # Ingest model
        model_data = components['ingestor'].ingest_model(model_path, format=format_type)

        # Benchmark each target
        results = {}
        for target in targets:
            hw_target = components['hardware_registry'].get_target(target)
            if hw_target:
                latencies = []
                throughputs = []

                for _ in range(runs):
                    profile_result = components['profiling_engine'].profile_model(
                        model_data, hw_target, run_dynamic=True
                    )
                    if profile_result.dynamic_profile:
                        latencies.append(profile_result.dynamic_profile.average_latency)
                        throughputs.append(profile_result.dynamic_profile.throughput)

                if latencies:
                    results[target] = {
                        'latency_ms': {
                            'mean': sum(latencies) / len(latencies),
                            'min': min(latencies),
                            'max': max(latencies)
                        },
                        'throughput_samples_per_sec': {
                            'mean': sum(throughputs) / len(throughputs),
                            'min': min(throughputs),
                            'max': max(throughputs)
                        }
                    }

        return jsonify({
            'success': True,
            'benchmark_results': results
        })
    except Exception as e:
        logger.error(f"Failed to benchmark model: {e}")
        return jsonify({'error': str(e)}), 500


# Create templates directory and basic HTML template
def create_templates():
    """Create basic HTML templates."""
    templates_dir = Path(__file__).parent / 'templates'
    templates_dir.mkdir(exist_ok=True)

    # Create index.html
    index_html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Chip Performance Optimizer</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .container { max-width: 1200px; margin: 0 auto; }
        .section { margin: 20px 0; padding: 20px; border: 1px solid #ddd; border-radius: 5px; }
        .form-group { margin: 10px 0; }
        label { display: block; margin-bottom: 5px; }
        input, select, button { padding: 8px; margin: 5px 0; }
        button { background: #007bff; color: white; border: none; cursor: pointer; }
        button:hover { background: #0056b3; }
        .results { margin: 20px 0; }
        .chart-container { width: 100%; height: 400px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>AI Chip Performance Optimizer</h1>

        <div class="section">
            <h2>Model Ingestion</h2>
            <div class="form-group">
                <label for="model_path">Model Path:</label>
                <input type="text" id="model_path" placeholder="path/to/model.onnx">
            </div>
            <div class="form-group">
                <label for="format">Format:</label>
                <select id="format">
                    <option value="auto">Auto</option>
                    <option value="pytorch">PyTorch</option>
                    <option value="onnx">ONNX</option>
                    <option value="tensorflow">TensorFlow</option>
                </select>
            </div>
            <button onclick="ingestModel()">Ingest Model</button>
            <div id="ingest_results" class="results"></div>
        </div>

        <div class="section">
            <h2>Hardware Targets</h2>
            <button onclick="loadTargets()">Load Available Targets</button>
            <div id="targets_list" class="results"></div>
        </div>

        <div class="section">
            <h2>Optimization</h2>
            <div class="form-group">
                <label>Targets:</label>
                <div id="target_checkboxes"></div>
            </div>
            <button onclick="optimizeModel()">Optimize Model</button>
            <div id="optimization_results" class="results"></div>
        </div>

        <div class="section">
            <h2>Benchmarking</h2>
            <div class="form-group">
                <label>Runs:</label>
                <input type="number" id="benchmark_runs" value="5" min="1" max="20">
            </div>
            <button onclick="benchmarkModel()">Run Benchmark</button>
            <div id="benchmark_results" class="results"></div>
        </div>

        <div class="section">
            <h2>Performance Charts</h2>
            <div class="chart-container">
                <canvas id="performanceChart"></canvas>
            </div>
        </div>
    </div>

    <script>
        let currentModel = null;
        let availableTargets = [];

        async function ingestModel() {
            const modelPath = document.getElementById('model_path').value;
            const format = document.getElementById('format').value;

            if (!modelPath) {
                alert('Please enter a model path');
                return;
            }

            try {
                const response = await fetch('/api/ingest', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model_path: modelPath, format: format })
                });

                const result = await response.json();
                if (result.success) {
                    currentModel = result.model_info;
                    document.getElementById('ingest_results').innerHTML =
                        `<pre>${JSON.stringify(result.model_info, null, 2)}</pre>`;
                } else {
                    document.getElementById('ingest_results').innerHTML =
                        `<p style="color: red;">Error: ${result.error}</p>`;
                }
            } catch (error) {
                document.getElementById('ingest_results').innerHTML =
                    `<p style="color: red;">Error: ${error.message}</p>`;
            }
        }

        async function loadTargets() {
            try {
                const response = await fetch('/api/targets');
                const result = await response.json();

                if (result.targets) {
                    availableTargets = result.targets;
                    let html = '<ul>';
                    result.targets.forEach(target => {
                        html += `<li>${target.name}: ${target.flops.toFixed(1)} GFLOPS, ${target.memory_gb} GB DRAM</li>`;
                    });
                    html += '</ul>';
                    document.getElementById('targets_list').innerHTML = html;

                    // Create checkboxes for optimization
                    let checkboxes = '';
                    result.targets.forEach(target => {
                        checkboxes += `<label><input type="checkbox" value="${target.name}" checked> ${target.name}</label><br>`;
                    });
                    document.getElementById('target_checkboxes').innerHTML = checkboxes;
                } else {
                    document.getElementById('targets_list').innerHTML =
                        `<p style="color: red;">Error: ${result.error}</p>`;
                }
            } catch (error) {
                document.getElementById('targets_list').innerHTML =
                    `<p style="color: red;">Error: ${error.message}</p>`;
            }
        }

        async function optimizeModel() {
            if (!currentModel) {
                alert('Please ingest a model first');
                return;
            }

            const checkboxes = document.querySelectorAll('#target_checkboxes input:checked');
            const targets = Array.from(checkboxes).map(cb => cb.value);

            if (targets.length === 0) {
                alert('Please select at least one target');
                return;
            }

            try {
                const response = await fetch('/api/optimize', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model_path: currentModel.path,
                        targets: targets,
                        format: currentModel.format
                    })
                });

                const result = await response.json();
                if (result.success) {
                    document.getElementById('optimization_results').innerHTML =
                        `<pre>${JSON.stringify(result.recommendations, null, 2)}</pre>`;
                } else {
                    document.getElementById('optimization_results').innerHTML =
                        `<p style="color: red;">Error: ${result.error}</p>`;
                }
            } catch (error) {
                document.getElementById('optimization_results').innerHTML =
                    `<p style="color: red;">Error: ${error.message}</p>`;
            }
        }

        async function benchmarkModel() {
            if (!currentModel) {
                alert('Please ingest a model first');
                return;
            }

            const checkboxes = document.querySelectorAll('#target_checkboxes input:checked');
            const targets = Array.from(checkboxes).map(cb => cb.value);
            const runs = document.getElementById('benchmark_runs').value;

            if (targets.length === 0) {
                alert('Please select at least one target');
                return;
            }

            try {
                const response = await fetch('/api/benchmark', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model_path: currentModel.path,
                        targets: targets,
                        runs: parseInt(runs),
                        format: currentModel.format
                    })
                });

                const result = await response.json();
                if (result.success) {
                    document.getElementById('benchmark_results').innerHTML =
                        `<pre>${JSON.stringify(result.benchmark_results, null, 2)}</pre>`;
                } else {
                    document.getElementById('benchmark_results').innerHTML =
                        `<p style="color: red;">Error: ${result.error}</p>`;
                }
            } catch (error) {
                document.getElementById('benchmark_results').innerHTML =
                    `<p style="color: red;">Error: ${error.message}</p>`;
            }
        }

        // Load targets on page load
        window.onload = loadTargets;
    </script>
</body>
</html>
    """

    with open(templates_dir / 'index.html', 'w') as f:
        f.write(index_html)


# Create templates on import
create_templates()


if __name__ == '__main__':
    app.run(debug=True)
