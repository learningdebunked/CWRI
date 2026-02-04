"""
Model Persistence Module for CVD Risk Prediction.

Provides standardized save/load functionality for all model types:
- Sklearn models (pickle/joblib)
- PyTorch models (state_dict)
- XGBoost/LightGBM native formats
- Model metadata and versioning
- Reproducibility tracking
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
from pathlib import Path
from datetime import datetime
import json
import hashlib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check for optional dependencies
try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    import pickle

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ModelMetadata:
    """Store and manage model metadata for reproducibility."""
    
    def __init__(
        self,
        model_name: str,
        model_type: str,
        version: str = "1.0.0",
        description: str = ""
    ):
        self.model_name = model_name
        self.model_type = model_type
        self.version = version
        self.description = description
        self.created_at = datetime.now().isoformat()
        self.training_info = {}
        self.performance_metrics = {}
        self.feature_names = []
        self.hyperparameters = {}
        self.data_hash = None
    
    def set_training_info(
        self,
        n_samples: int,
        n_features: int,
        feature_names: List[str] = None,
        train_date: str = None,
        random_seed: int = None
    ):
        """Set training information."""
        self.training_info = {
            'n_samples': n_samples,
            'n_features': n_features,
            'train_date': train_date or datetime.now().isoformat(),
            'random_seed': random_seed
        }
        if feature_names:
            self.feature_names = feature_names
    
    def set_performance(self, metrics: Dict[str, float]):
        """Set performance metrics."""
        self.performance_metrics = metrics
    
    def set_hyperparameters(self, params: Dict[str, Any]):
        """Set model hyperparameters."""
        self.hyperparameters = params
    
    def compute_data_hash(self, X: np.ndarray, y: np.ndarray = None):
        """Compute hash of training data for reproducibility tracking."""
        data_bytes = X.tobytes()
        if y is not None:
            data_bytes += y.tobytes()
        self.data_hash = hashlib.md5(data_bytes).hexdigest()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'model_name': self.model_name,
            'model_type': self.model_type,
            'version': self.version,
            'description': self.description,
            'created_at': self.created_at,
            'training_info': self.training_info,
            'performance_metrics': self.performance_metrics,
            'feature_names': self.feature_names,
            'hyperparameters': self.hyperparameters,
            'data_hash': self.data_hash
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelMetadata':
        """Create from dictionary."""
        metadata = cls(
            model_name=data['model_name'],
            model_type=data['model_type'],
            version=data.get('version', '1.0.0'),
            description=data.get('description', '')
        )
        metadata.created_at = data.get('created_at')
        metadata.training_info = data.get('training_info', {})
        metadata.performance_metrics = data.get('performance_metrics', {})
        metadata.feature_names = data.get('feature_names', [])
        metadata.hyperparameters = data.get('hyperparameters', {})
        metadata.data_hash = data.get('data_hash')
        return metadata


class ModelPersistence:
    """
    Unified model persistence for all model types.
    """
    
    SUPPORTED_TYPES = ['sklearn', 'xgboost', 'lightgbm', 'pytorch', 'keras', 'custom']
    
    def __init__(self, base_dir: str = "models"):
        """
        Initialize model persistence.
        
        Args:
            base_dir: Base directory for saving models
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
    
    def _detect_model_type(self, model: Any) -> str:
        """Auto-detect model type."""
        model_class = type(model).__name__.lower()
        module = type(model).__module__.lower()
        
        if 'xgboost' in module or 'xgb' in model_class:
            return 'xgboost'
        elif 'lightgbm' in module or 'lgb' in model_class:
            return 'lightgbm'
        elif 'torch' in module:
            return 'pytorch'
        elif 'keras' in module or 'tensorflow' in module:
            return 'keras'
        elif 'sklearn' in module or hasattr(model, 'fit'):
            return 'sklearn'
        else:
            return 'custom'
    
    def save(
        self,
        model: Any,
        model_name: str,
        metadata: ModelMetadata = None,
        model_type: str = 'auto',
        overwrite: bool = False
    ) -> Path:
        """
        Save model with metadata.
        
        Args:
            model: Model to save
            model_name: Name for the saved model
            metadata: Optional metadata
            model_type: Model type ('auto' for detection)
            overwrite: Whether to overwrite existing
            
        Returns:
            Path to saved model directory
        """
        if model_type == 'auto':
            model_type = self._detect_model_type(model)
        
        # Create model directory
        model_dir = self.base_dir / model_name
        if model_dir.exists() and not overwrite:
            # Add timestamp to avoid overwriting
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_dir = self.base_dir / f"{model_name}_{timestamp}"
        
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model based on type
        model_path = self._save_model(model, model_dir, model_type)
        
        # Create metadata if not provided
        if metadata is None:
            metadata = ModelMetadata(
                model_name=model_name,
                model_type=model_type
            )
        
        # Save metadata
        metadata_path = model_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata.to_dict(), f, indent=2, default=str)
        
        # Save model type info
        info = {
            'model_type': model_type,
            'model_file': model_path.name,
            'saved_at': datetime.now().isoformat()
        }
        with open(model_dir / "model_info.json", 'w') as f:
            json.dump(info, f, indent=2)
        
        logger.info(f"Model saved to {model_dir}")
        return model_dir
    
    def _save_model(self, model: Any, model_dir: Path, model_type: str) -> Path:
        """Save model based on type."""
        
        if model_type == 'sklearn':
            model_path = model_dir / "model.joblib"
            if JOBLIB_AVAILABLE:
                joblib.dump(model, model_path)
            else:
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
        
        elif model_type == 'xgboost':
            model_path = model_dir / "model.xgb"
            if hasattr(model, 'save_model'):
                model.save_model(str(model_path))
            else:
                # Fallback to joblib
                model_path = model_dir / "model.joblib"
                joblib.dump(model, model_path) if JOBLIB_AVAILABLE else pickle.dump(model, open(model_path, 'wb'))
        
        elif model_type == 'lightgbm':
            model_path = model_dir / "model.lgb"
            if hasattr(model, 'booster_'):
                model.booster_.save_model(str(model_path))
            elif hasattr(model, 'save_model'):
                model.save_model(str(model_path))
            else:
                model_path = model_dir / "model.joblib"
                joblib.dump(model, model_path) if JOBLIB_AVAILABLE else pickle.dump(model, open(model_path, 'wb'))
        
        elif model_type == 'pytorch':
            if not TORCH_AVAILABLE:
                raise ImportError("PyTorch required for saving PyTorch models")
            
            model_path = model_dir / "model.pt"
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_class': type(model).__name__
            }, model_path)
            
            # Also save full model for convenience
            torch.save(model, model_dir / "model_full.pt")
        
        elif model_type == 'keras':
            model_path = model_dir / "model.keras"
            model.save(str(model_path))
        
        else:  # custom
            model_path = model_dir / "model.pkl"
            if JOBLIB_AVAILABLE:
                joblib.dump(model, model_path)
            else:
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
        
        return model_path
    
    def load(
        self,
        model_name: str,
        model_class: Any = None
    ) -> Tuple[Any, ModelMetadata]:
        """
        Load model with metadata.
        
        Args:
            model_name: Name of saved model
            model_class: Model class for PyTorch (required for state_dict loading)
            
        Returns:
            Tuple of (model, metadata)
        """
        model_dir = self.base_dir / model_name
        
        if not model_dir.exists():
            raise FileNotFoundError(f"Model not found: {model_dir}")
        
        # Load model info
        with open(model_dir / "model_info.json", 'r') as f:
            info = json.load(f)
        
        model_type = info['model_type']
        model_file = info['model_file']
        
        # Load model
        model = self._load_model(model_dir / model_file, model_type, model_class)
        
        # Load metadata
        metadata_path = model_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = ModelMetadata.from_dict(json.load(f))
        else:
            metadata = None
        
        logger.info(f"Model loaded from {model_dir}")
        return model, metadata
    
    def _load_model(self, model_path: Path, model_type: str, model_class: Any = None) -> Any:
        """Load model based on type."""
        
        if model_type == 'sklearn':
            if JOBLIB_AVAILABLE:
                return joblib.load(model_path)
            else:
                with open(model_path, 'rb') as f:
                    return pickle.load(f)
        
        elif model_type == 'xgboost':
            if model_path.suffix == '.xgb':
                import xgboost as xgb
                model = xgb.XGBClassifier()
                model.load_model(str(model_path))
                return model
            else:
                return joblib.load(model_path) if JOBLIB_AVAILABLE else pickle.load(open(model_path, 'rb'))
        
        elif model_type == 'lightgbm':
            if model_path.suffix == '.lgb':
                import lightgbm as lgb
                return lgb.Booster(model_file=str(model_path))
            else:
                return joblib.load(model_path) if JOBLIB_AVAILABLE else pickle.load(open(model_path, 'rb'))
        
        elif model_type == 'pytorch':
            if not TORCH_AVAILABLE:
                raise ImportError("PyTorch required for loading PyTorch models")
            
            # Try loading full model first
            full_model_path = model_path.parent / "model_full.pt"
            if full_model_path.exists():
                return torch.load(full_model_path)
            
            # Load state dict
            checkpoint = torch.load(model_path)
            if model_class is None:
                raise ValueError("model_class required for loading PyTorch state_dict")
            
            model = model_class()
            model.load_state_dict(checkpoint['model_state_dict'])
            return model
        
        elif model_type == 'keras':
            from tensorflow import keras
            return keras.models.load_model(str(model_path))
        
        else:
            if JOBLIB_AVAILABLE:
                return joblib.load(model_path)
            else:
                with open(model_path, 'rb') as f:
                    return pickle.load(f)
    
    def list_models(self) -> List[Dict[str, Any]]:
        """List all saved models."""
        models = []
        
        for model_dir in self.base_dir.iterdir():
            if model_dir.is_dir():
                info_path = model_dir / "model_info.json"
                if info_path.exists():
                    with open(info_path, 'r') as f:
                        info = json.load(f)
                    info['name'] = model_dir.name
                    info['path'] = str(model_dir)
                    models.append(info)
        
        return models
    
    def delete(self, model_name: str):
        """Delete a saved model."""
        import shutil
        model_dir = self.base_dir / model_name
        if model_dir.exists():
            shutil.rmtree(model_dir)
            logger.info(f"Deleted model: {model_name}")
        else:
            logger.warning(f"Model not found: {model_name}")


class ModelRegistry:
    """
    Model registry for tracking and versioning models.
    """
    
    def __init__(self, registry_path: str = "models/registry.json"):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry = self._load_registry()
    
    def _load_registry(self) -> Dict[str, Any]:
        """Load registry from file."""
        if self.registry_path.exists():
            with open(self.registry_path, 'r') as f:
                return json.load(f)
        return {'models': {}, 'production': {}}
    
    def _save_registry(self):
        """Save registry to file."""
        with open(self.registry_path, 'w') as f:
            json.dump(self.registry, f, indent=2, default=str)
    
    def register(
        self,
        model_name: str,
        model_path: str,
        version: str,
        metrics: Dict[str, float] = None,
        tags: List[str] = None
    ):
        """Register a model version."""
        if model_name not in self.registry['models']:
            self.registry['models'][model_name] = {'versions': {}}
        
        self.registry['models'][model_name]['versions'][version] = {
            'path': model_path,
            'registered_at': datetime.now().isoformat(),
            'metrics': metrics or {},
            'tags': tags or []
        }
        
        self._save_registry()
        logger.info(f"Registered {model_name} version {version}")
    
    def promote_to_production(self, model_name: str, version: str):
        """Promote a model version to production."""
        if model_name not in self.registry['models']:
            raise ValueError(f"Model not found: {model_name}")
        
        if version not in self.registry['models'][model_name]['versions']:
            raise ValueError(f"Version not found: {version}")
        
        self.registry['production'][model_name] = {
            'version': version,
            'promoted_at': datetime.now().isoformat()
        }
        
        self._save_registry()
        logger.info(f"Promoted {model_name} version {version} to production")
    
    def get_production_model(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get production model info."""
        if model_name in self.registry['production']:
            prod_info = self.registry['production'][model_name]
            version = prod_info['version']
            return self.registry['models'][model_name]['versions'][version]
        return None
    
    def list_versions(self, model_name: str) -> List[str]:
        """List all versions of a model."""
        if model_name in self.registry['models']:
            return list(self.registry['models'][model_name]['versions'].keys())
        return []


def save_model(
    model: Any,
    path: str,
    metadata: Dict[str, Any] = None
) -> Path:
    """
    Convenience function to save a model.
    
    Args:
        model: Model to save
        path: Save path
        metadata: Optional metadata dict
        
    Returns:
        Path to saved model
    """
    persistence = ModelPersistence(base_dir=str(Path(path).parent))
    model_name = Path(path).stem
    
    meta = None
    if metadata:
        meta = ModelMetadata(
            model_name=model_name,
            model_type=metadata.get('model_type', 'auto'),
            version=metadata.get('version', '1.0.0'),
            description=metadata.get('description', '')
        )
        if 'metrics' in metadata:
            meta.set_performance(metadata['metrics'])
        if 'hyperparameters' in metadata:
            meta.set_hyperparameters(metadata['hyperparameters'])
    
    return persistence.save(model, model_name, meta)


def load_model(path: str) -> Tuple[Any, Optional[ModelMetadata]]:
    """
    Convenience function to load a model.
    
    Args:
        path: Path to model directory
        
    Returns:
        Tuple of (model, metadata)
    """
    path = Path(path)
    persistence = ModelPersistence(base_dir=str(path.parent))
    return persistence.load(path.name)
