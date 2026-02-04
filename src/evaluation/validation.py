"""
Model validation utilities for CVD risk prediction.
Includes cross-validation, temporal validation, and external validation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from sklearn.model_selection import (
    StratifiedKFold, TimeSeriesSplit, cross_val_predict
)
from sklearn.metrics import roc_auc_score
import logging

from .metrics import CVDMetrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelValidator:
    """Comprehensive model validation for CVD risk prediction."""
    
    def __init__(self, metrics_calculator: Optional[CVDMetrics] = None):
        """
        Initialize validator.
        
        Args:
            metrics_calculator: Optional CVDMetrics instance
        """
        self.metrics = metrics_calculator or CVDMetrics()
        self.validation_results = {}
    
    def cross_validate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        n_folds: int = 5,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Perform stratified k-fold cross-validation.
        
        Args:
            model: Model with fit/predict_proba methods
            X: Features
            y: Labels
            n_folds: Number of folds
            random_state: Random seed
        
        Returns:
            Dictionary with CV results
        """
        logger.info(f"Running {n_folds}-fold cross-validation")
        
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        
        fold_results = []
        all_predictions = np.zeros(len(y))
        
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Clone and fit model
            model_clone = self._clone_model(model)
            model_clone.fit(X_train, y_train)
            
            # Predict
            y_proba = model_clone.predict_proba(X_val)[:, 1]
            all_predictions[val_idx] = y_proba
            
            # Calculate metrics
            fold_metrics = self.metrics.calculate_all_metrics(y_val, y_proba)
            fold_metrics['fold'] = fold + 1
            fold_results.append(fold_metrics)
            
            logger.info(f"Fold {fold + 1}: AUC = {fold_metrics['auc_roc']:.4f}")
        
        # Aggregate results
        results_df = pd.DataFrame(fold_results)
        
        summary = {}
        for col in results_df.columns:
            if col != 'fold' and results_df[col].dtype in ['float64', 'int64']:
                summary[f'{col}_mean'] = results_df[col].mean()
                summary[f'{col}_std'] = results_df[col].std()
        
        # Overall metrics on pooled predictions
        overall_metrics = self.metrics.calculate_all_metrics(y, all_predictions)
        
        self.validation_results['cross_validation'] = {
            'fold_results': results_df,
            'summary': summary,
            'overall_metrics': overall_metrics,
            'predictions': all_predictions
        }
        
        return self.validation_results['cross_validation']
    
    def temporal_validation(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: np.ndarray,
        n_splits: int = 5,
        gap: int = 0
    ) -> Dict[str, Any]:
        """
        Perform temporal (time-series) validation.
        
        Args:
            model: Model with fit/predict_proba methods
            X: Features
            y: Labels
            timestamps: Timestamp for each sample
            n_splits: Number of temporal splits
            gap: Gap between train and test
        
        Returns:
            Dictionary with temporal validation results
        """
        logger.info(f"Running temporal validation with {n_splits} splits")
        
        # Sort by timestamp
        order = np.argsort(timestamps)
        X_sorted = X[order]
        y_sorted = y[order]
        
        tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
        
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_sorted)):
            X_train, X_val = X_sorted[train_idx], X_sorted[val_idx]
            y_train, y_val = y_sorted[train_idx], y_sorted[val_idx]
            
            model_clone = self._clone_model(model)
            model_clone.fit(X_train, y_train)
            
            y_proba = model_clone.predict_proba(X_val)[:, 1]
            
            fold_metrics = self.metrics.calculate_all_metrics(y_val, y_proba)
            fold_metrics['fold'] = fold + 1
            fold_metrics['train_size'] = len(train_idx)
            fold_metrics['val_size'] = len(val_idx)
            fold_results.append(fold_metrics)
            
            logger.info(f"Temporal fold {fold + 1}: AUC = {fold_metrics['auc_roc']:.4f}")
        
        results_df = pd.DataFrame(fold_results)
        
        self.validation_results['temporal_validation'] = {
            'fold_results': results_df,
            'summary': {
                'auc_roc_mean': results_df['auc_roc'].mean(),
                'auc_roc_std': results_df['auc_roc'].std()
            }
        }
        
        return self.validation_results['temporal_validation']
    
    def external_validation(
        self,
        model: Any,
        X_external: np.ndarray,
        y_external: np.ndarray,
        dataset_name: str = "external"
    ) -> Dict[str, Any]:
        """
        Validate model on external dataset.
        
        Args:
            model: Fitted model
            X_external: External features
            y_external: External labels
            dataset_name: Name of external dataset
        
        Returns:
            Dictionary with external validation results
        """
        logger.info(f"Running external validation on {dataset_name}")
        
        y_proba = model.predict_proba(X_external)[:, 1]
        
        metrics = self.metrics.calculate_all_metrics(y_external, y_proba)
        
        # Bootstrap confidence intervals
        auc_point, auc_lower, auc_upper = self.metrics.bootstrap_ci(
            y_external, y_proba, roc_auc_score, n_bootstrap=500
        )
        
        results = {
            'dataset': dataset_name,
            'n_samples': len(y_external),
            'prevalence': y_external.mean(),
            'metrics': metrics,
            'auc_ci': {
                'point': auc_point,
                'lower': auc_lower,
                'upper': auc_upper
            }
        }
        
        self.validation_results[f'external_{dataset_name}'] = results
        
        logger.info(f"External AUC: {auc_point:.4f} (95% CI: {auc_lower:.4f}-{auc_upper:.4f})")
        
        return results
    
    def subgroup_analysis(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        subgroup_variable: np.ndarray,
        subgroup_name: str = "subgroup"
    ) -> pd.DataFrame:
        """
        Analyze model performance across subgroups.
        
        Args:
            model: Fitted model
            X: Features
            y: Labels
            subgroup_variable: Variable defining subgroups
            subgroup_name: Name of subgroup variable
        
        Returns:
            DataFrame with subgroup results
        """
        logger.info(f"Running subgroup analysis by {subgroup_name}")
        
        unique_groups = np.unique(subgroup_variable)
        results = []
        
        for group in unique_groups:
            mask = subgroup_variable == group
            X_group = X[mask]
            y_group = y[mask]
            
            if len(y_group) < 10:
                continue
            
            y_proba = model.predict_proba(X_group)[:, 1]
            
            try:
                auc = roc_auc_score(y_group, y_proba)
            except:
                auc = np.nan
            
            results.append({
                subgroup_name: group,
                'n_samples': len(y_group),
                'prevalence': y_group.mean(),
                'auc_roc': auc,
                'mean_predicted_risk': y_proba.mean()
            })
        
        return pd.DataFrame(results)
    
    def calibration_validation(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        n_bins: int = 10
    ) -> Dict[str, Any]:
        """
        Validate model calibration.
        
        Args:
            model: Fitted model
            X: Features
            y: Labels
            n_bins: Number of calibration bins
        
        Returns:
            Dictionary with calibration results
        """
        y_proba = model.predict_proba(X)[:, 1]
        
        # Create calibration bins
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(y_proba, bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        
        calibration_data = []
        
        for i in range(n_bins):
            mask = bin_indices == i
            if mask.sum() > 0:
                calibration_data.append({
                    'bin': i + 1,
                    'bin_lower': bin_edges[i],
                    'bin_upper': bin_edges[i + 1],
                    'n_samples': mask.sum(),
                    'mean_predicted': y_proba[mask].mean(),
                    'observed_rate': y[mask].mean()
                })
        
        calibration_df = pd.DataFrame(calibration_data)
        
        # Calculate calibration metrics
        calibration_metrics = self.metrics.calibration_metrics(y, y_proba, n_bins)
        
        return {
            'calibration_table': calibration_df,
            'metrics': calibration_metrics
        }
    
    def fairness_analysis(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        protected_attribute: np.ndarray,
        attribute_name: str = "protected"
    ) -> Dict[str, Any]:
        """
        Analyze model fairness across protected groups.
        
        Args:
            model: Fitted model
            X: Features
            y: Labels
            protected_attribute: Protected attribute values
            attribute_name: Name of protected attribute
        
        Returns:
            Dictionary with fairness metrics
        """
        logger.info(f"Running fairness analysis by {attribute_name}")
        
        y_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        
        groups = np.unique(protected_attribute)
        
        group_metrics = {}
        
        for group in groups:
            mask = protected_attribute == group
            
            # Calculate metrics for this group
            try:
                auc = roc_auc_score(y[mask], y_proba[mask])
            except:
                auc = np.nan
            
            tp = ((y_pred[mask] == 1) & (y[mask] == 1)).sum()
            fp = ((y_pred[mask] == 1) & (y[mask] == 0)).sum()
            fn = ((y_pred[mask] == 0) & (y[mask] == 1)).sum()
            tn = ((y_pred[mask] == 0) & (y[mask] == 0)).sum()
            
            group_metrics[group] = {
                'n_samples': mask.sum(),
                'prevalence': y[mask].mean(),
                'positive_rate': y_pred[mask].mean(),
                'auc_roc': auc,
                'tpr': tp / (tp + fn) if (tp + fn) > 0 else 0,
                'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
                'ppv': tp / (tp + fp) if (tp + fp) > 0 else 0
            }
        
        # Calculate fairness metrics
        if len(groups) == 2:
            g1, g2 = groups
            
            # Demographic parity difference
            dp_diff = abs(
                group_metrics[g1]['positive_rate'] -
                group_metrics[g2]['positive_rate']
            )
            
            # Equalized odds difference
            tpr_diff = abs(
                group_metrics[g1]['tpr'] -
                group_metrics[g2]['tpr']
            )
            fpr_diff = abs(
                group_metrics[g1]['fpr'] -
                group_metrics[g2]['fpr']
            )
            
            fairness_metrics = {
                'demographic_parity_difference': dp_diff,
                'equalized_odds_tpr_difference': tpr_diff,
                'equalized_odds_fpr_difference': fpr_diff,
                'auc_difference': abs(
                    group_metrics[g1]['auc_roc'] -
                    group_metrics[g2]['auc_roc']
                )
            }
        else:
            fairness_metrics = {}
        
        return {
            'group_metrics': group_metrics,
            'fairness_metrics': fairness_metrics
        }
    
    def _clone_model(self, model: Any) -> Any:
        """Clone a model for cross-validation."""
        try:
            from sklearn.base import clone
            return clone(model)
        except:
            # For custom models, try to create new instance
            if hasattr(model, '_clone'):
                return model._clone()
            else:
                import copy
                return copy.deepcopy(model)
    
    def get_validation_summary(self) -> pd.DataFrame:
        """Get summary of all validation results."""
        summary = []
        
        for val_type, results in self.validation_results.items():
            if 'summary' in results:
                row = {'validation_type': val_type}
                row.update(results['summary'])
                summary.append(row)
            elif 'metrics' in results:
                row = {'validation_type': val_type}
                row.update(results['metrics'])
                summary.append(row)
        
        return pd.DataFrame(summary)


if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    
    # Generate synthetic data
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        random_state=42
    )
    
    # Create model
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    
    print("=== Model Validation Test ===")
    validator = ModelValidator()
    
    # Cross-validation
    print("\n--- Cross-Validation ---")
    cv_results = validator.cross_validate(model, X, y, n_folds=5)
    print(f"CV AUC: {cv_results['summary']['auc_roc_mean']:.4f} ± {cv_results['summary']['auc_roc_std']:.4f}")
    
    # Subgroup analysis
    print("\n--- Subgroup Analysis ---")
    age_groups = np.random.choice(['young', 'middle', 'old'], len(y))
    model.fit(X, y)
    subgroup_results = validator.subgroup_analysis(model, X, y, age_groups, 'age_group')
    print(subgroup_results)
    
    # Fairness analysis
    print("\n--- Fairness Analysis ---")
    gender = np.random.binomial(1, 0.5, len(y))
    fairness_results = validator.fairness_analysis(model, X, y, gender, 'gender')
    print(f"Demographic parity difference: {fairness_results['fairness_metrics'].get('demographic_parity_difference', 'N/A'):.4f}")
    
    # Calibration validation
    print("\n--- Calibration Validation ---")
    cal_results = validator.calibration_validation(model, X, y)
    print(cal_results['calibration_table'])
