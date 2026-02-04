"""
Gradient boosting models for CVD risk prediction.
Implements XGBoost, LightGBM, and CatBoost with hyperparameter tuning.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split
import logging

from .base_model import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GradientBoostingModel(BaseModel):
    """Gradient boosting model for CVD risk prediction."""
    
    SUPPORTED_TYPES = ['xgboost', 'lightgbm', 'catboost']
    
    DEFAULT_PARAMS = {
        'xgboost': {
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.01,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 1,
            'gamma': 0,
            'reg_alpha': 0,
            'reg_lambda': 1,
            'random_state': 42,
            'n_jobs': -1,
            'eval_metric': 'auc',
        },
        'lightgbm': {
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.01,
            'num_leaves': 31,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'min_child_samples': 20,
            'reg_alpha': 0,
            'reg_lambda': 1,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1,
        },
        'catboost': {
            'iterations': 500,
            'depth': 6,
            'learning_rate': 0.01,
            'l2_leaf_reg': 3,
            'random_seed': 42,
            'verbose': False,
        }
    }
    
    def __init__(
        self,
        model_type: str = 'xgboost',
        config: Optional[Dict] = None
    ):
        """
        Initialize gradient boosting model.
        
        Args:
            model_type: Type of model ('xgboost', 'lightgbm', 'catboost')
            config: Model configuration overrides
        """
        super().__init__(config)
        
        if model_type not in self.SUPPORTED_TYPES:
            raise ValueError(f"model_type must be one of {self.SUPPORTED_TYPES}")
        
        self.model_type = model_type
        self.params = self.DEFAULT_PARAMS[model_type].copy()
        
        if config:
            self.params.update(config)
        
        self._init_model()
    
    def _init_model(self):
        """Initialize the underlying model."""
        if self.model_type == 'xgboost':
            try:
                from xgboost import XGBClassifier
                self.model = XGBClassifier(**self.params)
            except ImportError:
                logger.warning("XGBoost not installed, using sklearn GradientBoosting")
                from sklearn.ensemble import GradientBoostingClassifier
                sklearn_params = {
                    'n_estimators': self.params.get('n_estimators', 100),
                    'max_depth': self.params.get('max_depth', 6),
                    'learning_rate': self.params.get('learning_rate', 0.1),
                    'subsample': self.params.get('subsample', 0.8),
                    'random_state': self.params.get('random_state', 42),
                }
                self.model = GradientBoostingClassifier(**sklearn_params)
        
        elif self.model_type == 'lightgbm':
            try:
                from lightgbm import LGBMClassifier
                self.model = LGBMClassifier(**self.params)
            except ImportError:
                logger.warning("LightGBM not installed, falling back to XGBoost")
                self.model_type = 'xgboost'
                self._init_model()
        
        elif self.model_type == 'catboost':
            try:
                from catboost import CatBoostClassifier
                self.model = CatBoostClassifier(**self.params)
            except ImportError:
                logger.warning("CatBoost not installed, falling back to XGBoost")
                self.model_type = 'xgboost'
                self._init_model()
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        early_stopping_rounds: int = 50
    ) -> 'GradientBoostingModel':
        """
        Fit the gradient boosting model.
        
        Args:
            X: Training features
            y: Training labels
            eval_set: Optional validation set (X_val, y_val)
            early_stopping_rounds: Early stopping patience
        
        Returns:
            Self for chaining
        """
        logger.info(f"Training {self.model_type} model on {X.shape[0]} samples")
        
        # Create validation set if not provided
        if eval_set is None:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.15, random_state=42, stratify=y
            )
            eval_set = (X_val, y_val)
        else:
            X_train, y_train = X, y
            X_val, y_val = eval_set
        
        # Fit with early stopping
        if self.model_type == 'xgboost':
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        elif self.model_type == 'lightgbm':
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
            )
        elif self.model_type == 'catboost':
            self.model.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=early_stopping_rounds,
            )
        else:
            # Fallback sklearn model
            self.model.fit(X_train, y_train)
        
        self.is_fitted = True
        
        # Store training metrics
        train_metrics = self.evaluate(X_train, y_train)
        val_metrics = self.evaluate(X_val, y_val)
        
        self.training_metrics = {
            'train': train_metrics,
            'validation': val_metrics
        }
        
        logger.info(f"Training AUC: {train_metrics['auc_roc']:.4f}")
        logger.info(f"Validation AUC: {val_metrics['auc_roc']:.4f}")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get feature importance from the model."""
        if not self.is_fitted:
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
        else:
            return None
        
        if self.feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(importance))]
        else:
            feature_names = self.feature_names
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return df
    
    def _clone(self) -> 'GradientBoostingModel':
        """Create a clone of this model."""
        return GradientBoostingModel(
            model_type=self.model_type,
            config=self.params.copy()
        )


class EnsembleModel(BaseModel):
    """Ensemble of multiple gradient boosting models."""
    
    def __init__(
        self,
        model_types: List[str] = None,
        weights: Optional[List[float]] = None,
        config: Optional[Dict] = None
    ):
        """
        Initialize ensemble model.
        
        Args:
            model_types: List of model types to ensemble
            weights: Optional weights for each model
            config: Configuration for all models
        """
        super().__init__(config)
        
        self.model_types = model_types or ['xgboost', 'lightgbm']
        self.weights = weights or [1.0 / len(self.model_types)] * len(self.model_types)
        self.models = []
        
        for model_type in self.model_types:
            try:
                model = GradientBoostingModel(model_type=model_type, config=config)
                self.models.append(model)
            except Exception as e:
                logger.warning(f"Could not initialize {model_type}: {e}")
        
        # Normalize weights
        if len(self.models) != len(self.weights):
            self.weights = [1.0 / len(self.models)] * len(self.models)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'EnsembleModel':
        """Fit all models in the ensemble."""
        logger.info(f"Training ensemble of {len(self.models)} models")
        
        for i, model in enumerate(self.models):
            logger.info(f"Training model {i + 1}: {model.model_type}")
            model.fit(X, y)
        
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using weighted voting."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities using weighted average."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        probas = []
        for model, weight in zip(self.models, self.weights):
            proba = model.predict_proba(X)
            probas.append(proba * weight)
        
        return np.sum(probas, axis=0)
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get averaged feature importance across models."""
        if not self.is_fitted:
            return None
        
        importance_dfs = []
        for model in self.models:
            imp = model.get_feature_importance()
            if imp is not None:
                importance_dfs.append(imp)
        
        if not importance_dfs:
            return None
        
        # Average importance across models
        combined = importance_dfs[0].copy()
        for df in importance_dfs[1:]:
            combined = combined.merge(df, on='feature', suffixes=('', '_other'))
            combined['importance'] = (
                combined['importance'] + combined['importance_other']
            ) / 2
            combined = combined.drop(columns=['importance_other'])
        
        return combined.sort_values('importance', ascending=False)
    
    def _clone(self) -> 'EnsembleModel':
        """Create a clone of this ensemble."""
        return EnsembleModel(
            model_types=self.model_types.copy(),
            weights=self.weights.copy(),
            config=self.config.copy()
        )


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    # Generate synthetic data
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("\n=== Testing XGBoost Model ===")
    xgb_model = GradientBoostingModel(model_type='xgboost')
    xgb_model.fit(X_train, y_train)
    metrics = xgb_model.evaluate(X_test, y_test)
    print(f"Test AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"Test AUC-PR: {metrics['auc_pr']:.4f}")
    
    print("\n=== Testing Ensemble Model ===")
    ensemble = EnsembleModel(model_types=['xgboost'])
    ensemble.fit(X_train, y_train)
    metrics = ensemble.evaluate(X_test, y_test)
    print(f"Ensemble Test AUC-ROC: {metrics['auc_roc']:.4f}")
    
    print("\n=== Cross-Validation ===")
    cv_results = xgb_model.cross_validate(X, y, n_folds=5)
    print(f"CV AUC-ROC: {cv_results['auc_roc'][0]:.4f} ± {cv_results['auc_roc'][1]:.4f}")
