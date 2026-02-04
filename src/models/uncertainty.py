"""
Uncertainty Quantification for CVD Risk Prediction.
Implements Bayesian approaches, conformal prediction, and ensemble uncertainty.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_predict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BayesianRiskPredictor(BaseEstimator, ClassifierMixin):
    """
    Bayesian approach to CVD risk prediction with uncertainty quantification.
    Uses Monte Carlo Dropout or ensemble methods for uncertainty estimation.
    """
    
    def __init__(
        self,
        base_model: str = 'rf',
        n_estimators: int = 100,
        mc_samples: int = 50,
        random_state: int = 42
    ):
        """
        Initialize Bayesian predictor.
        
        Args:
            base_model: Base model type ('rf', 'gb', 'nn')
            n_estimators: Number of estimators for ensemble
            mc_samples: Number of Monte Carlo samples
            random_state: Random seed
        """
        self.base_model = base_model
        self.n_estimators = n_estimators
        self.mc_samples = mc_samples
        self.random_state = random_state
        self.models = []
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BayesianRiskPredictor':
        """
        Fit ensemble of models for uncertainty estimation.
        
        Args:
            X: Feature array
            y: Target array
        
        Returns:
            Self for chaining
        """
        logger.info(f"Fitting Bayesian ensemble with {self.n_estimators} models")
        
        np.random.seed(self.random_state)
        
        for i in range(self.n_estimators):
            # Bootstrap sample
            idx = np.random.choice(len(X), len(X), replace=True)
            X_boot, y_boot = X[idx], y[idx]
            
            # Create and fit model
            model = self._create_base_model(random_state=self.random_state + i)
            model.fit(X_boot, y_boot)
            self.models.append(model)
        
        self.is_fitted = True
        logger.info("Bayesian ensemble fitted")
        return self
    
    def _create_base_model(self, random_state: int) -> Any:
        """Create base model instance."""
        if self.base_model == 'rf':
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(
                n_estimators=50,
                max_depth=8,
                random_state=random_state
            )
        elif self.base_model == 'gb':
            from sklearn.ensemble import GradientBoostingClassifier
            return GradientBoostingClassifier(
                n_estimators=50,
                max_depth=4,
                random_state=random_state
            )
        else:
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(
                max_iter=1000,
                random_state=random_state
            )
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (mean of ensemble).
        
        Args:
            X: Feature array
        
        Returns:
            Probability array
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        predictions = self._get_all_predictions(X)
        return predictions.mean(axis=0)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)
    
    def _get_all_predictions(self, X: np.ndarray) -> np.ndarray:
        """Get predictions from all ensemble members."""
        predictions = []
        
        for model in self.models:
            pred = model.predict_proba(X)
            predictions.append(pred)
        
        return np.array(predictions)
    
    def predict_with_uncertainty(
        self,
        X: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Predict with uncertainty estimates.
        
        Args:
            X: Feature array
        
        Returns:
            Dictionary with predictions and uncertainty measures
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        all_preds = self._get_all_predictions(X)
        
        # Mean prediction
        mean_pred = all_preds.mean(axis=0)[:, 1]
        
        # Epistemic uncertainty (model uncertainty) - variance across ensemble
        epistemic = all_preds[:, :, 1].var(axis=0)
        
        # Aleatoric uncertainty (data uncertainty) - average entropy
        aleatoric = np.mean([
            -p[:, 1] * np.log(p[:, 1] + 1e-10) - 
            p[:, 0] * np.log(p[:, 0] + 1e-10)
            for p in all_preds
        ], axis=0)
        
        # Total uncertainty
        total_uncertainty = epistemic + aleatoric
        
        # Confidence interval
        lower = np.percentile(all_preds[:, :, 1], 2.5, axis=0)
        upper = np.percentile(all_preds[:, :, 1], 97.5, axis=0)
        
        return {
            'prediction': mean_pred,
            'epistemic_uncertainty': epistemic,
            'aleatoric_uncertainty': aleatoric,
            'total_uncertainty': total_uncertainty,
            'ci_lower': lower,
            'ci_upper': upper,
            'ci_width': upper - lower
        }
    
    def calibrate_uncertainty(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray
    ) -> Dict[str, float]:
        """
        Calibrate and evaluate uncertainty estimates.
        
        Args:
            X_cal: Calibration features
            y_cal: Calibration labels
        
        Returns:
            Calibration metrics
        """
        results = self.predict_with_uncertainty(X_cal)
        
        # Check if true values fall within confidence intervals
        in_ci = (y_cal >= results['ci_lower']) & (y_cal <= results['ci_upper'])
        coverage = in_ci.mean()
        
        # Calibration by uncertainty bins
        uncertainty = results['total_uncertainty']
        n_bins = 10
        bin_edges = np.percentile(uncertainty, np.linspace(0, 100, n_bins + 1))
        
        calibration_data = []
        for i in range(n_bins):
            mask = (uncertainty >= bin_edges[i]) & (uncertainty < bin_edges[i + 1])
            if mask.sum() > 0:
                pred_in_bin = results['prediction'][mask]
                true_in_bin = y_cal[mask]
                
                # Accuracy in bin
                accuracy = ((pred_in_bin >= 0.5) == true_in_bin).mean()
                mean_uncertainty = uncertainty[mask].mean()
                
                calibration_data.append({
                    'bin': i,
                    'mean_uncertainty': mean_uncertainty,
                    'accuracy': accuracy,
                    'n_samples': mask.sum()
                })
        
        # Expected calibration error for uncertainty
        cal_df = pd.DataFrame(calibration_data)
        
        return {
            'coverage_95ci': coverage,
            'mean_ci_width': results['ci_width'].mean(),
            'calibration_data': cal_df
        }


class ConformalPredictor:
    """
    Conformal prediction for distribution-free uncertainty quantification.
    Provides valid prediction intervals with coverage guarantees.
    """
    
    def __init__(
        self,
        base_model: Any,
        alpha: float = 0.1
    ):
        """
        Initialize conformal predictor.
        
        Args:
            base_model: Base prediction model
            alpha: Significance level (1-alpha = coverage)
        """
        self.base_model = base_model
        self.alpha = alpha
        self.calibration_scores = None
        self.quantile = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'ConformalPredictor':
        """
        Fit base model.
        
        Args:
            X: Feature array
            y: Target array
        
        Returns:
            Self for chaining
        """
        self.base_model.fit(X, y)
        return self
    
    def calibrate(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray
    ) -> 'ConformalPredictor':
        """
        Calibrate conformal predictor on held-out data.
        
        Args:
            X_cal: Calibration features
            y_cal: Calibration labels
        
        Returns:
            Self for chaining
        """
        # Get predictions on calibration set
        if hasattr(self.base_model, 'predict_proba'):
            cal_preds = self.base_model.predict_proba(X_cal)[:, 1]
        else:
            cal_preds = self.base_model.predict(X_cal)
        
        # Compute nonconformity scores
        # For classification: 1 - probability of true class
        self.calibration_scores = np.where(
            y_cal == 1,
            1 - cal_preds,
            cal_preds
        )
        
        # Compute quantile
        n = len(self.calibration_scores)
        self.quantile = np.quantile(
            self.calibration_scores,
            np.ceil((n + 1) * (1 - self.alpha)) / n
        )
        
        logger.info(f"Conformal calibration complete. Quantile: {self.quantile:.4f}")
        return self
    
    def predict_set(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Predict with conformal prediction sets.
        
        Args:
            X: Feature array
        
        Returns:
            Dictionary with predictions and prediction sets
        """
        if self.quantile is None:
            raise ValueError("Must calibrate before prediction")
        
        if hasattr(self.base_model, 'predict_proba'):
            proba = self.base_model.predict_proba(X)[:, 1]
        else:
            proba = self.base_model.predict(X)
        
        # Prediction set: classes with nonconformity score <= quantile
        # For binary: include class 1 if 1-proba <= quantile
        # Include class 0 if proba <= quantile
        
        include_class_1 = (1 - proba) <= self.quantile
        include_class_0 = proba <= self.quantile
        
        # Prediction interval for probability
        lower = np.maximum(0, proba - self.quantile)
        upper = np.minimum(1, proba + self.quantile)
        
        return {
            'prediction': proba,
            'prediction_set_0': include_class_0,
            'prediction_set_1': include_class_1,
            'set_size': include_class_0.astype(int) + include_class_1.astype(int),
            'interval_lower': lower,
            'interval_upper': upper
        }
    
    def evaluate_coverage(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate coverage on test set.
        
        Args:
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Coverage metrics
        """
        results = self.predict_set(X_test)
        
        # Check if true class is in prediction set
        covered = np.where(
            y_test == 1,
            results['prediction_set_1'],
            results['prediction_set_0']
        )
        
        coverage = covered.mean()
        avg_set_size = results['set_size'].mean()
        
        return {
            'coverage': coverage,
            'target_coverage': 1 - self.alpha,
            'average_set_size': avg_set_size,
            'empty_sets': (results['set_size'] == 0).mean(),
            'singleton_sets': (results['set_size'] == 1).mean()
        }


class EnsembleUncertainty:
    """
    Ensemble-based uncertainty using multiple model types.
    Captures model uncertainty through disagreement.
    """
    
    def __init__(self, random_state: int = 42):
        """Initialize ensemble."""
        self.random_state = random_state
        self.models = {}
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'EnsembleUncertainty':
        """
        Fit diverse ensemble of models.
        
        Args:
            X: Feature array
            y: Target array
        
        Returns:
            Self for chaining
        """
        from sklearn.ensemble import (
            RandomForestClassifier, 
            GradientBoostingClassifier,
            AdaBoostClassifier
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        
        logger.info("Fitting diverse model ensemble")
        
        # Different model types
        self.models = {
            'rf': RandomForestClassifier(
                n_estimators=100, max_depth=8, random_state=self.random_state
            ),
            'gb': GradientBoostingClassifier(
                n_estimators=100, max_depth=4, random_state=self.random_state
            ),
            'lr': LogisticRegression(
                max_iter=1000, random_state=self.random_state
            ),
            'mlp': MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=500, 
                random_state=self.random_state
            ),
            'ada': AdaBoostClassifier(
                n_estimators=50, random_state=self.random_state
            )
        }
        
        for name, model in self.models.items():
            try:
                model.fit(X, y)
                logger.info(f"  Fitted {name}")
            except Exception as e:
                logger.warning(f"  Failed to fit {name}: {e}")
        
        self.is_fitted = True
        return self
    
    def predict_with_uncertainty(
        self,
        X: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Predict with ensemble uncertainty.
        
        Args:
            X: Feature array
        
        Returns:
            Dictionary with predictions and uncertainty
        """
        if not self.is_fitted:
            raise ValueError("Must fit before prediction")
        
        predictions = []
        
        for name, model in self.models.items():
            try:
                pred = model.predict_proba(X)[:, 1]
                predictions.append(pred)
            except:
                pass
        
        predictions = np.array(predictions)
        
        # Mean prediction
        mean_pred = predictions.mean(axis=0)
        
        # Uncertainty as disagreement (std across models)
        uncertainty = predictions.std(axis=0)
        
        # Range
        pred_min = predictions.min(axis=0)
        pred_max = predictions.max(axis=0)
        
        return {
            'prediction': mean_pred,
            'uncertainty': uncertainty,
            'min_prediction': pred_min,
            'max_prediction': pred_max,
            'range': pred_max - pred_min,
            'individual_predictions': predictions
        }
    
    def get_model_agreement(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Get proportion of models agreeing on classification.
        
        Args:
            X: Feature array
            threshold: Classification threshold
        
        Returns:
            Agreement proportion for each sample
        """
        results = self.predict_with_uncertainty(X)
        
        # Count models predicting positive
        positive_votes = (results['individual_predictions'] >= threshold).sum(axis=0)
        n_models = len(results['individual_predictions'])
        
        # Agreement is max of positive/negative proportion
        agreement = np.maximum(
            positive_votes / n_models,
            1 - positive_votes / n_models
        )
        
        return agreement


def create_prediction_intervals(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    method: str = 'conformal',
    alpha: float = 0.1
) -> Dict[str, np.ndarray]:
    """
    Create prediction intervals using specified method.
    
    Args:
        model: Base prediction model
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        method: Interval method ('conformal', 'bootstrap', 'bayesian')
        alpha: Significance level
    
    Returns:
        Dictionary with predictions and intervals
    """
    if method == 'conformal':
        # Split training data for calibration
        from sklearn.model_selection import train_test_split
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )
        
        predictor = ConformalPredictor(model, alpha=alpha)
        predictor.fit(X_fit, y_fit)
        predictor.calibrate(X_cal, y_cal)
        
        return predictor.predict_set(X_test)
    
    elif method == 'bootstrap':
        predictor = BayesianRiskPredictor(n_estimators=50)
        predictor.fit(X_train, y_train)
        
        return predictor.predict_with_uncertainty(X_test)
    
    elif method == 'ensemble':
        predictor = EnsembleUncertainty()
        predictor.fit(X_train, y_train)
        
        results = predictor.predict_with_uncertainty(X_test)
        
        # Convert to interval format
        z = 1.96  # 95% CI
        results['interval_lower'] = np.maximum(0, results['prediction'] - z * results['uncertainty'])
        results['interval_upper'] = np.minimum(1, results['prediction'] + z * results['uncertainty'])
        
        return results
    
    else:
        raise ValueError(f"Unknown method: {method}")


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    
    # Generate test data
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    print("=== Uncertainty Quantification Test ===")
    
    # Bayesian predictor
    print("\n--- Bayesian Ensemble ---")
    bayesian = BayesianRiskPredictor(n_estimators=20)
    bayesian.fit(X_train, y_train)
    
    results = bayesian.predict_with_uncertainty(X_test[:10])
    print(f"Predictions: {results['prediction'][:5]}")
    print(f"Epistemic uncertainty: {results['epistemic_uncertainty'][:5]}")
    print(f"95% CI width: {results['ci_width'][:5]}")
    
    # Conformal prediction
    print("\n--- Conformal Prediction ---")
    base_model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    conformal = ConformalPredictor(base_model, alpha=0.1)
    conformal.fit(X_fit, y_fit)
    conformal.calibrate(X_cal, y_cal)
    
    coverage = conformal.evaluate_coverage(X_test, y_test)
    print(f"Coverage: {coverage['coverage']:.3f} (target: {coverage['target_coverage']:.3f})")
    print(f"Average set size: {coverage['average_set_size']:.3f}")
    
    # Ensemble uncertainty
    print("\n--- Ensemble Uncertainty ---")
    ensemble = EnsembleUncertainty()
    ensemble.fit(X_train, y_train)
    
    ens_results = ensemble.predict_with_uncertainty(X_test[:10])
    print(f"Predictions: {ens_results['prediction'][:5]}")
    print(f"Uncertainty (std): {ens_results['uncertainty'][:5]}")
    print(f"Model agreement: {ensemble.get_model_agreement(X_test[:10])[:5]}")
