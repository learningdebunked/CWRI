"""
Model Training with Integrated Data Sources.

This module provides utilities for training all CVD risk prediction models
using the integrated data from grocery, wearable, and clinical sources.

Supports:
- Gradient Boosting models
- Deep Learning models
- Differential Privacy models
- Federated Learning
- Survival Analysis
- Uncertainty Quantification
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntegratedModelTrainer:
    """
    Train and evaluate CVD risk prediction models using integrated data.
    
    Provides a unified interface for:
    - Loading integrated data from multiple sources
    - Training various model types
    - Evaluating with comprehensive metrics
    - Feature importance analysis by data source
    """
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize trainer.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        self.data = None
        self.models = {}
        self.results = {}
        
    def load_data(
        self,
        n_samples: int = 5000,
        grocery_source: str = 'instacart',
        wearable_source: str = 'fitbit',
        include_clinical: bool = True
    ) -> Dict[str, Any]:
        """
        Load integrated data for training.
        
        Args:
            n_samples: Number of samples
            grocery_source: Grocery data source
            wearable_source: Wearable data source
            include_clinical: Include clinical features
            
        Returns:
            Loaded data dictionary
        """
        from ..data.integrated_loader import IntegratedCVDDataLoader
        
        loader = IntegratedCVDDataLoader(
            grocery_source=grocery_source,
            wearable_source=wearable_source,
            include_clinical=include_clinical,
            random_seed=self.random_seed
        )
        
        self.data = loader.load_all(n_samples=n_samples)
        self.loader = loader
        self.splits = loader.split_data()
        
        logger.info(f"Loaded {self.data['metadata']['n_samples']} samples with {self.data['metadata']['n_features']} features")
        
        return self.data
    
    def train_gradient_boosting(self, model_type: str = 'xgboost') -> Dict[str, Any]:
        """
        Train gradient boosting model.
        
        Args:
            model_type: 'xgboost', 'lightgbm', or 'sklearn'
            
        Returns:
            Training results
        """
        from .gradient_boosting import GradientBoostingModel
        
        logger.info(f"Training {model_type} gradient boosting model...")
        
        model = GradientBoostingModel(config={
            'model_type': model_type,
            'n_estimators': 100,
            'max_depth': 5,
            'learning_rate': 0.1
        })
        
        model.fit(self.splits['X_train'], self.splits['y_train'])
        
        # Evaluate
        metrics = model.evaluate(self.splits['X_test'], self.splits['y_test'])
        
        # Feature importance
        importance = model.get_feature_importance()
        if importance is not None:
            importance['feature_name'] = [self.data['feature_names'][i] for i in range(len(importance))]
        
        self.models['gradient_boosting'] = model
        self.results['gradient_boosting'] = {
            'metrics': metrics,
            'feature_importance': importance
        }
        
        logger.info(f"Gradient Boosting AUC: {metrics['auc_roc']:.4f}")
        
        return self.results['gradient_boosting']
    
    def train_deep_learning(self, epochs: int = 50) -> Dict[str, Any]:
        """
        Train deep learning model.
        
        Args:
            epochs: Number of training epochs
            
        Returns:
            Training results
        """
        from .deep_learning import DeepLearningClassifier
        
        logger.info("Training deep learning model...")
        
        model = DeepLearningClassifier(config={
            'hidden_layers': [128, 64, 32],
            'dropout': 0.3,
            'learning_rate': 0.001,
            'epochs': epochs,
            'batch_size': 64
        })
        
        model.fit(
            self.splits['X_train'], self.splits['y_train'],
            X_val=self.splits['X_val'], y_val=self.splits['y_val']
        )
        
        metrics = model.evaluate(self.splits['X_test'], self.splits['y_test'])
        
        self.models['deep_learning'] = model
        self.results['deep_learning'] = {'metrics': metrics}
        
        logger.info(f"Deep Learning AUC: {metrics['auc_roc']:.4f}")
        
        return self.results['deep_learning']
    
    def train_differential_privacy(self, epsilon: float = 1.0) -> Dict[str, Any]:
        """
        Train differentially private model.
        
        Args:
            epsilon: Privacy budget
            
        Returns:
            Training results
        """
        from .differential_privacy import DPModel
        
        logger.info(f"Training DP model with epsilon={epsilon}...")
        
        model = DPModel(config={
            'epsilon': epsilon,
            'epochs': 30,
            'hidden_layers': [64, 32]
        })
        
        model.fit(
            self.splits['X_train'], self.splits['y_train'],
            X_val=self.splits['X_val'], y_val=self.splits['y_val']
        )
        
        metrics = model.evaluate(self.splits['X_test'], self.splits['y_test'])
        privacy = model.get_privacy_spent()
        
        self.models['dp_model'] = model
        self.results['dp_model'] = {
            'metrics': metrics,
            'privacy': privacy
        }
        
        logger.info(f"DP Model AUC: {metrics['auc_roc']:.4f}, Epsilon spent: {privacy['epsilon']:.2f}")
        
        return self.results['dp_model']
    
    def train_federated(self, n_clients: int = 5, rounds: int = 10) -> Dict[str, Any]:
        """
        Train federated learning model.
        
        Args:
            n_clients: Number of federated clients
            rounds: Number of communication rounds
            
        Returns:
            Training results
        """
        from .federated_learning import FederatedLearning
        
        logger.info(f"Training federated model with {n_clients} clients...")
        
        model = FederatedLearning(
            n_clients=n_clients,
            rounds=rounds,
            local_epochs=5
        )
        
        model.fit(
            self.splits['X_train'], self.splits['y_train'],
            X_val=self.splits['X_val'], y_val=self.splits['y_val']
        )
        
        metrics = model.evaluate(self.splits['X_test'], self.splits['y_test'])
        
        self.models['federated'] = model
        self.results['federated'] = {'metrics': metrics}
        
        logger.info(f"Federated Model AUC: {metrics['auc_roc']:.4f}")
        
        return self.results['federated']
    
    def train_survival(self) -> Dict[str, Any]:
        """
        Train survival analysis model.
        
        Returns:
            Training results
        """
        from .survival_analysis import SurvivalAnalysis
        
        logger.info("Training survival analysis model...")
        
        # Prepare survival data
        train_df = pd.DataFrame(self.splits['X_train'], columns=self.data['feature_names'])
        train_df['time'] = self.data['time_to_event'][:len(train_df)]
        train_df['event'] = self.data['event_observed'][:len(train_df)]
        
        test_df = pd.DataFrame(self.splits['X_test'], columns=self.data['feature_names'])
        
        model = SurvivalAnalysis()
        model.fit(train_df, duration_col='time', event_col='event')
        
        # Get concordance index
        c_index = model.concordance_index if hasattr(model, 'concordance_index') else None
        
        self.models['survival'] = model
        self.results['survival'] = {
            'concordance_index': c_index
        }
        
        if c_index:
            logger.info(f"Survival Model C-index: {c_index:.4f}")
        
        return self.results['survival']
    
    def train_uncertainty(self) -> Dict[str, Any]:
        """
        Train model with uncertainty quantification.
        
        Returns:
            Training results with uncertainty estimates
        """
        from .uncertainty import BayesianRiskPredictor, ConformalPredictor
        
        logger.info("Training Bayesian ensemble for uncertainty...")
        
        # Bayesian ensemble
        bayesian = BayesianRiskPredictor(n_estimators=20)
        bayesian.fit(self.splits['X_train'], self.splits['y_train'])
        
        uncertainty_results = bayesian.predict_with_uncertainty(self.splits['X_test'])
        
        # Conformal prediction
        from sklearn.ensemble import RandomForestClassifier
        base_model = RandomForestClassifier(n_estimators=100, random_state=self.random_seed)
        
        conformal = ConformalPredictor(base_model, alpha=0.1)
        conformal.fit(self.splits['X_train'], self.splits['y_train'])
        conformal.calibrate(self.splits['X_val'], self.splits['y_val'])
        
        coverage = conformal.evaluate_coverage(self.splits['X_test'], self.splits['y_test'])
        
        self.models['bayesian'] = bayesian
        self.models['conformal'] = conformal
        self.results['uncertainty'] = {
            'mean_epistemic': uncertainty_results['epistemic_uncertainty'].mean(),
            'mean_aleatoric': uncertainty_results['aleatoric_uncertainty'].mean(),
            'conformal_coverage': coverage['coverage']
        }
        
        logger.info(f"Conformal coverage: {coverage['coverage']:.3f}")
        
        return self.results['uncertainty']
    
    def train_all(self) -> Dict[str, Any]:
        """
        Train all model types.
        
        Returns:
            Results for all models
        """
        logger.info("Training all models...")
        
        self.train_gradient_boosting()
        self.train_deep_learning(epochs=30)
        self.train_differential_privacy(epsilon=2.0)
        self.train_federated(n_clients=5, rounds=5)
        self.train_uncertainty()
        
        return self.results
    
    def analyze_feature_importance_by_source(self) -> pd.DataFrame:
        """
        Analyze feature importance grouped by data source.
        
        Returns:
            DataFrame with importance by source
        """
        if 'gradient_boosting' not in self.results:
            self.train_gradient_boosting()
        
        importance = self.results['gradient_boosting']['feature_importance']
        if importance is None:
            return pd.DataFrame()
        
        # Group features by source
        feature_groups = self.loader.get_feature_groups()
        
        source_importance = []
        for source, features in feature_groups.items():
            source_features = importance[importance['feature_name'].isin(features)]
            if len(source_features) > 0:
                source_importance.append({
                    'source': source,
                    'total_importance': source_features['importance'].sum(),
                    'mean_importance': source_features['importance'].mean(),
                    'n_features': len(source_features),
                    'top_feature': source_features.iloc[0]['feature_name'] if len(source_features) > 0 else None
                })
        
        return pd.DataFrame(source_importance).sort_values('total_importance', ascending=False)
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary of all training results.
        
        Returns:
            Summary dictionary
        """
        summary = {
            'data': {
                'n_samples': self.data['metadata']['n_samples'],
                'n_features': self.data['metadata']['n_features'],
                'cvd_event_rate': self.data['metadata']['cvd_event_rate']
            },
            'models': {}
        }
        
        for model_name, result in self.results.items():
            if 'metrics' in result:
                summary['models'][model_name] = {
                    'auc_roc': result['metrics'].get('auc_roc'),
                    'accuracy': result['metrics'].get('accuracy')
                }
            elif 'concordance_index' in result:
                summary['models'][model_name] = {
                    'c_index': result['concordance_index']
                }
        
        return summary


def train_cvd_models_with_integrated_data(
    n_samples: int = 5000,
    grocery_source: str = 'instacart',
    wearable_source: str = 'fitbit',
    include_clinical: bool = True,
    train_all: bool = True
) -> Dict[str, Any]:
    """
    Convenience function to train CVD models with integrated data.
    
    Args:
        n_samples: Number of samples
        grocery_source: Grocery data source
        wearable_source: Wearable data source
        include_clinical: Include clinical features
        train_all: Train all model types
        
    Returns:
        Training results
    """
    trainer = IntegratedModelTrainer()
    trainer.load_data(
        n_samples=n_samples,
        grocery_source=grocery_source,
        wearable_source=wearable_source,
        include_clinical=include_clinical
    )
    
    if train_all:
        trainer.train_all()
    else:
        trainer.train_gradient_boosting()
    
    return {
        'trainer': trainer,
        'results': trainer.results,
        'summary': trainer.get_summary(),
        'feature_importance_by_source': trainer.analyze_feature_importance_by_source()
    }


if __name__ == "__main__":
    print("=== Training CVD Models with Integrated Data ===\n")
    
    # Train with integrated data
    result = train_cvd_models_with_integrated_data(
        n_samples=2000,
        grocery_source='instacart',
        wearable_source='fitbit',
        include_clinical=True,
        train_all=False  # Just gradient boosting for quick test
    )
    
    print("\n=== Training Summary ===")
    summary = result['summary']
    print(f"Data: {summary['data']['n_samples']} samples, {summary['data']['n_features']} features")
    print(f"CVD event rate: {summary['data']['cvd_event_rate']:.2%}")
    
    print("\nModel Performance:")
    for model, metrics in summary['models'].items():
        if 'auc_roc' in metrics:
            print(f"  {model}: AUC={metrics['auc_roc']:.4f}")
        elif 'c_index' in metrics:
            print(f"  {model}: C-index={metrics['c_index']:.4f}")
    
    print("\nFeature Importance by Source:")
    print(result['feature_importance_by_source'])
