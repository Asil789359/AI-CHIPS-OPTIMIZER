"""
Model ingestion layer for loading and analyzing AI models.
"""

import torch
import onnx
import onnxruntime as ort
from typing import Dict, Any, Optional, Union
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ModelIngestor:
    """Handles ingestion of AI models from various formats."""

    def __init__(self):
        self.supported_formats = ['pytorch', 'onnx', 'tensorflow']
        self.loaded_models: Dict[str, Any] = {}

    def load_pytorch_model(self, model_path: str, model_class: Optional[type] = None) -> torch.nn.Module:
        """Load PyTorch model from file."""
        try:
            if model_class:
                model = model_class()
                model.load_state_dict(torch.load(model_path, map_location='cpu'))
            else:
                model = torch.load(model_path, map_location='cpu')
            logger.info(f"Loaded PyTorch model from {model_path}")
            return model
        except Exception as e:
            logger.error(f"Failed to load PyTorch model: {e}")
            raise

    def load_onnx_model(self, model_path: str) -> onnx.ModelProto:
        """Load ONNX model from file."""
        try:
            model = onnx.load(model_path)
            onnx.checker.check_model(model)
            logger.info(f"Loaded ONNX model from {model_path}")
            return model
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}")
            raise

    def load_tensorflow_model(self, model_path: str):
        """Load TensorFlow model from file."""
        try:
            import tensorflow as tf
            model = tf.saved_model.load(model_path)
            logger.info(f"Loaded TensorFlow model from {model_path}")
            return model
        except ImportError:
            logger.error("TensorFlow not installed")
            raise
        except Exception as e:
            logger.error(f"Failed to load TensorFlow model: {e}")
            raise

    def ingest_model(self, model_path: str, format: str = 'auto', **kwargs) -> Dict[str, Any]:
        """
        Ingest model and extract metadata.

        Args:
            model_path: Path to the model file
            format: Model format ('pytorch', 'onnx', 'tensorflow', 'auto')
            **kwargs: Additional arguments for loading

        Returns:
            Dict containing model and metadata
        """
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Auto-detect format if not specified
        if format == 'auto':
            if path.suffix == '.pt' or path.suffix == '.pth':
                format = 'pytorch'
            elif path.suffix == '.onnx':
                format = 'onnx'
            elif path.is_dir() or path.suffix in ['.pb', '.h5']:
                format = 'tensorflow'
            else:
                raise ValueError(f"Cannot auto-detect format for {path}")

        if format not in self.supported_formats:
            raise ValueError(f"Unsupported format: {format}")

        # Load model
        if format == 'pytorch':
            model = self.load_pytorch_model(str(path), **kwargs)
        elif format == 'onnx':
            model = self.load_onnx_model(str(path))
        elif format == 'tensorflow':
            model = self.load_tensorflow_model(str(path))

        # Extract metadata
        metadata = self._extract_metadata(model, format)

        result = {
            'model': model,
            'format': format,
            'metadata': metadata,
            'path': str(path)
        }

        self.loaded_models[path.stem] = result
        return result

    def _extract_metadata(self, model: Any, format: str) -> Dict[str, Any]:
        """Extract metadata from loaded model."""
        metadata = {
            'format': format,
            'parameters': 0,
            'layers': 0,
            'input_shape': None,
            'output_shape': None
        }

        try:
            if format == 'pytorch':
                metadata['parameters'] = sum(p.numel() for p in model.parameters())
                metadata['layers'] = len(list(model.modules()))

                # Try to infer input/output shapes
                if hasattr(model, 'forward'):
                    # This is a simplified inference - in practice, you'd need more sophisticated analysis
                    metadata['input_shape'] = 'unknown'
                    metadata['output_shape'] = 'unknown'

            elif format == 'onnx':
                # Extract from ONNX graph
                graph = model.graph
                metadata['layers'] = len(graph.node)
                # Count parameters from initializers
                param_count = 0
                for init in graph.initializer:
                    param_count += onnx.numpy_helper.to_array(init).size
                metadata['parameters'] = param_count

                # Input/output shapes
                if graph.input:
                    metadata['input_shape'] = [dim.dim_value for dim in graph.input[0].type.tensor_type.shape.dim if dim.dim_value > 0]
                if graph.output:
                    metadata['output_shape'] = [dim.dim_value for dim in graph.output[0].type.tensor_type.shape.dim if dim.dim_value > 0]

            elif format == 'tensorflow':
                # Basic TensorFlow metadata
                metadata['layers'] = len(model.signatures)
                # Parameter counting for TF is more complex

        except Exception as e:
            logger.warning(f"Failed to extract full metadata: {e}")

        return metadata

    def get_loaded_models(self) -> Dict[str, Dict[str, Any]]:
        """Get all loaded models."""
        return self.loaded_models.copy()
