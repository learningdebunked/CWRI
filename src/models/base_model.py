"""
Base model class for CVD risk prediction.
Provides common interface for all model implementations.
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    classification_report, confusion_matrix
)
import joblib
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for CVD risk prediction models."""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize base model.
        
        Args:
            config: Model configuration dictionary
        """
        self.config = config or {}
        self.model = None
        self.feature_names = None
        self.is_fitted = False
        self.training_metrics = {}
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BaseModel':
        """
        Fit the model on training data.
        
        Args:
            X: Feature array
            y: Target array
        
        Returns:
            Self for chaining
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Feature array
        
        Returns:
            Predicted class labels
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature array
        
        Returns:
            Predicted probabilities
        """
        pass
    
    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            X: Feature array
            y: True labels
            threshold: Classification threshold
        
        Returns:
            Dictionary of evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        y_proba = self.predict_proba(X)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
        
        metrics = {
            'auc_roc': roc_auc_score(y, y_proba),
            'auc_pr': average_precision_score(y, y_proba),
            'brier_score': brier_score_loss(y, y_proba),
            'accuracy': (y_pred == y).mean(),
            'sensitivity': (y_pred[y == 1] == 1).mean() if (y == 1).sum() > 0 else 0,
            'specificity': (y_pred[y == 0] == 0).mean() if (y == 0).sum() > 0 else 0,
        }
        
        # Positive predictive value
        if (y_pred == 1).sum() > 0:
            metrics['ppv'] = (y[y_pred == 1] == 1).mean()
        else:
            metrics['ppv'] = 0
        
        # Negative predictive value
        if (y_pred == 0).sum() > 0:
            metrics['npv'] = (y[y_pred == 0] == 0).mean()
        else:
            metrics['npv'] = 0
        
        return metrics
    
    def cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_folds: int = 5,
        random_state: int = 42
    ) -> Dict[str, Tuple[float, float]]:
        """
        Perform cross-validation.
        
        Args:
            X: Feature array
            y: Target array
            n_folds: Number of CV folds
            random_state: Random seed
        
        Returns:
            Dictionary with mean and std for each metric
        """
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        
        fold_metrics = []
        
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Clone and fit model
            model_clone = self._clone()
            model_clone.fit(X_train, y_train)
            
            # Evaluate
            metrics = model_clone.evaluate(X_val, y_val)
            fold_metrics.append(metrics)
            
            logger.info(f"Fold {fold + 1}: AUC-ROC = {metrics['auc_roc']:.4f}")
        
        # Aggregate results
        results = {}
        for metric in fold_metrics[0].keys():
            values = [m[metric] for m in fold_metrics]
            results[metric] = (np.mean(values), np.std(values))
        
        return results
    
    def _clone(self) -> 'BaseModel':
        """Create a clone of this model with same config."""
        return self.__class__(self.config.copy())
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Get feature importance if available.
        
        Returns:
            DataFrame with feature importance or None
        """
        return None
    
    def save(self, filepath: str):
        """Save model to file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'model': self.model,
            'config': self.config,
            'feature_names': self.feature_names,
            'is_fitted': self.is_fitted,
            'training_metrics': self.training_metrics
        }, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> 'BaseModel':
        """Load model from file."""
        data = joblib.load(filepath)
        self.model = data['model']
        self.config = data['config']
        self.feature_names = data['feature_names']
        self.is_fitted = data['is_fitted']
        self.training_metrics = data['training_metrics']
        logger.info(f"Model loaded from {filepath}")
        return self
    
    def set_feature_names(self, names: List[str]):
        """Set feature names for interpretability."""
        self.feature_names = names
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get summary of model configuration and performance."""
        return {
            'model_type': self.__class__.__name__,
            'config': self.config,
            'is_fitted': self.is_fitted,
            'n_features': len(self.feature_names) if self.feature_names else None,
            'training_metrics': self.training_metrics
        }
