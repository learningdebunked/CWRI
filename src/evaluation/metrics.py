"""
Comprehensive evaluation metrics for CVD risk prediction models.
Includes discrimination, calibration, and clinical utility metrics.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    roc_curve, precision_recall_curve, confusion_matrix,
    f1_score, matthews_corrcoef
)
from sklearn.calibration import calibration_curve
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CVDMetrics:
    """Comprehensive metrics for CVD risk prediction evaluation."""
    
    def __init__(self):
        """Initialize metrics calculator."""
        self.results = {}
    
    def calculate_all_metrics(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Calculate all evaluation metrics.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            threshold: Classification threshold
        
        Returns:
            Dictionary with all metrics
        """
        y_pred = (y_proba >= threshold).astype(int)
        
        metrics = {}
        
        # Discrimination metrics
        metrics.update(self.discrimination_metrics(y_true, y_proba))
        
        # Calibration metrics
        metrics.update(self.calibration_metrics(y_true, y_proba))
        
        # Classification metrics
        metrics.update(self.classification_metrics(y_true, y_pred))
        
        # Clinical utility metrics
        metrics.update(self.clinical_utility_metrics(y_true, y_proba, threshold))
        
        self.results = metrics
        return metrics
    
    def discrimination_metrics(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate discrimination metrics.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
        
        Returns:
            Dictionary with discrimination metrics
        """
        metrics = {}
        
        # AUC-ROC
        metrics['auc_roc'] = roc_auc_score(y_true, y_proba)
        
        # AUC-PR (Average Precision)
        metrics['auc_pr'] = average_precision_score(y_true, y_proba)
        
        # C-statistic (same as AUC for binary outcomes)
        metrics['c_statistic'] = metrics['auc_roc']
        
        # Discrimination slope
        metrics['discrimination_slope'] = (
            y_proba[y_true == 1].mean() - y_proba[y_true == 0].mean()
        )
        
        # Integrated Discrimination Improvement (IDI) placeholder
        # Would need a reference model for actual calculation
        
        return metrics
    
    def calibration_metrics(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bins: int = 10
    ) -> Dict[str, float]:
        """
        Calculate calibration metrics.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            n_bins: Number of calibration bins
        
        Returns:
            Dictionary with calibration metrics
        """
        metrics = {}
        
        # Brier score
        metrics['brier_score'] = brier_score_loss(y_true, y_proba)
        
        # Brier skill score (relative to baseline)
        baseline_prob = y_true.mean()
        baseline_brier = brier_score_loss(y_true, np.full_like(y_proba, baseline_prob))
        metrics['brier_skill_score'] = 1 - (metrics['brier_score'] / baseline_brier)
        
        # Calibration curve
        try:
            prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins)
            
            # Expected Calibration Error (ECE)
            bin_counts = np.histogram(y_proba, bins=n_bins, range=(0, 1))[0]
            bin_weights = bin_counts / len(y_proba)
            
            # Pad arrays if needed
            if len(prob_true) < n_bins:
                prob_true = np.pad(prob_true, (0, n_bins - len(prob_true)))
                prob_pred = np.pad(prob_pred, (0, n_bins - len(prob_pred)))
                bin_weights = bin_weights[:len(prob_true)]
            
            metrics['ece'] = np.sum(
                bin_weights[:len(prob_true)] * np.abs(prob_true - prob_pred)
            )
            
            # Maximum Calibration Error (MCE)
            metrics['mce'] = np.max(np.abs(prob_true - prob_pred))
            
        except Exception as e:
            logger.warning(f"Could not calculate calibration curve: {e}")
            metrics['ece'] = np.nan
            metrics['mce'] = np.nan
        
        # Hosmer-Lemeshow statistic (simplified)
        metrics['hosmer_lemeshow'] = self._hosmer_lemeshow(y_true, y_proba, n_bins)
        
        return metrics
    
    def _hosmer_lemeshow(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """Calculate Hosmer-Lemeshow statistic."""
        try:
            # Sort by predicted probability
            order = np.argsort(y_proba)
            y_true_sorted = y_true[order]
            y_proba_sorted = y_proba[order]
            
            # Create bins
            bin_size = len(y_true) // n_bins
            hl_stat = 0
            
            for i in range(n_bins):
                start = i * bin_size
                end = start + bin_size if i < n_bins - 1 else len(y_true)
                
                observed = y_true_sorted[start:end].sum()
                expected = y_proba_sorted[start:end].sum()
                n_bin = end - start
                
                if expected > 0 and expected < n_bin:
                    hl_stat += (observed - expected) ** 2 / (expected * (1 - expected / n_bin))
            
            return hl_stat
        except:
            return np.nan
    
    def classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        
        Returns:
            Dictionary with classification metrics
        """
        metrics = {}
        
        # Confusion matrix elements
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Basic metrics
        metrics['accuracy'] = (tp + tn) / (tp + tn + fp + fn)
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        # F1 score
        metrics['f1_score'] = f1_score(y_true, y_pred)
        
        # Matthews Correlation Coefficient
        metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
        
        # Youden's J statistic
        metrics['youden_j'] = metrics['sensitivity'] + metrics['specificity'] - 1
        
        # Balanced accuracy
        metrics['balanced_accuracy'] = (metrics['sensitivity'] + metrics['specificity']) / 2
        
        return metrics
    
    def clinical_utility_metrics(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Calculate clinical utility metrics.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            threshold: Risk threshold
        
        Returns:
            Dictionary with clinical utility metrics
        """
        metrics = {}
        
        y_pred = (y_proba >= threshold).astype(int)
        
        # Number Needed to Screen (NNS)
        # Number of people to screen to find one case
        if y_pred.sum() > 0:
            metrics['nns'] = len(y_pred) / y_true[y_pred == 1].sum() if y_true[y_pred == 1].sum() > 0 else float('inf')
        else:
            metrics['nns'] = float('inf')
        
        # Net Benefit
        n = len(y_true)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        
        # Net benefit at threshold
        odds = threshold / (1 - threshold) if threshold < 1 else float('inf')
        metrics['net_benefit'] = (tp / n) - (fp / n) * odds
        
        # Standardized net benefit
        prevalence = y_true.mean()
        max_net_benefit = prevalence
        metrics['standardized_net_benefit'] = (
            metrics['net_benefit'] / max_net_benefit
            if max_net_benefit > 0 else 0
        )
        
        # Decision curve analysis points
        metrics['treat_all_net_benefit'] = prevalence - (1 - prevalence) * odds
        metrics['treat_none_net_benefit'] = 0
        
        return metrics
    
    def calculate_net_benefit_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        thresholds: np.ndarray = None
    ) -> pd.DataFrame:
        """
        Calculate net benefit across thresholds for decision curve analysis.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            thresholds: Array of thresholds to evaluate
        
        Returns:
            DataFrame with net benefit at each threshold
        """
        if thresholds is None:
            thresholds = np.linspace(0.01, 0.99, 99)
        
        n = len(y_true)
        prevalence = y_true.mean()
        
        results = []
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            
            tp = ((y_pred == 1) & (y_true == 1)).sum()
            fp = ((y_pred == 1) & (y_true == 0)).sum()
            
            odds = threshold / (1 - threshold)
            
            # Model net benefit
            nb_model = (tp / n) - (fp / n) * odds
            
            # Treat all net benefit
            nb_all = prevalence - (1 - prevalence) * odds
            
            results.append({
                'threshold': threshold,
                'net_benefit_model': nb_model,
                'net_benefit_all': nb_all,
                'net_benefit_none': 0
            })
        
        return pd.DataFrame(results)
    
    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        method: str = 'youden'
    ) -> float:
        """
        Find optimal classification threshold.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            method: Optimization method ('youden', 'f1', 'cost')
        
        Returns:
            Optimal threshold
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        
        if method == 'youden':
            # Maximize Youden's J = sensitivity + specificity - 1
            j_scores = tpr - fpr
            optimal_idx = np.argmax(j_scores)
        
        elif method == 'f1':
            # Maximize F1 score
            f1_scores = []
            for thresh in thresholds:
                y_pred = (y_proba >= thresh).astype(int)
                f1_scores.append(f1_score(y_true, y_pred))
            optimal_idx = np.argmax(f1_scores)
        
        elif method == 'cost':
            # Minimize cost (assuming FN is 5x worse than FP)
            fn_cost = 5
            fp_cost = 1
            costs = fn_cost * (1 - tpr) + fp_cost * fpr
            optimal_idx = np.argmin(costs)
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return thresholds[optimal_idx]
    
    def compare_models(
        self,
        y_true: np.ndarray,
        model_predictions: Dict[str, np.ndarray]
    ) -> pd.DataFrame:
        """
        Compare multiple models.
        
        Args:
            y_true: True labels
            model_predictions: Dictionary of model name -> predictions
        
        Returns:
            DataFrame comparing model performance
        """
        results = []
        
        for model_name, y_proba in model_predictions.items():
            metrics = self.calculate_all_metrics(y_true, y_proba)
            metrics['model'] = model_name
            results.append(metrics)
        
        df = pd.DataFrame(results)
        df = df.set_index('model')
        
        return df
    
    def bootstrap_ci(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        metric_func: callable,
        n_bootstrap: int = 1000,
        ci: float = 0.95
    ) -> Tuple[float, float, float]:
        """
        Calculate bootstrap confidence interval for a metric.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            metric_func: Function to calculate metric
            n_bootstrap: Number of bootstrap samples
            ci: Confidence interval level
        
        Returns:
            Tuple of (point estimate, lower CI, upper CI)
        """
        n = len(y_true)
        bootstrap_values = []
        
        for _ in range(n_bootstrap):
            idx = np.random.choice(n, n, replace=True)
            value = metric_func(y_true[idx], y_proba[idx])
            bootstrap_values.append(value)
        
        point_estimate = metric_func(y_true, y_proba)
        alpha = (1 - ci) / 2
        lower = np.percentile(bootstrap_values, alpha * 100)
        upper = np.percentile(bootstrap_values, (1 - alpha) * 100)
        
        return point_estimate, lower, upper


if __name__ == "__main__":
    # Test metrics
    np.random.seed(42)
    
    n = 1000
    y_true = np.random.binomial(1, 0.2, n)
    
    # Generate predictions correlated with true labels
    y_proba = np.random.beta(2, 5, n)
    y_proba[y_true == 1] = np.random.beta(5, 2, y_true.sum())
    
    print("=== CVD Metrics Test ===")
    metrics_calc = CVDMetrics()
    
    all_metrics = metrics_calc.calculate_all_metrics(y_true, y_proba)
    
    print("\nDiscrimination Metrics:")
    print(f"  AUC-ROC: {all_metrics['auc_roc']:.4f}")
    print(f"  AUC-PR: {all_metrics['auc_pr']:.4f}")
    print(f"  Discrimination Slope: {all_metrics['discrimination_slope']:.4f}")
    
    print("\nCalibration Metrics:")
    print(f"  Brier Score: {all_metrics['brier_score']:.4f}")
    print(f"  Brier Skill Score: {all_metrics['brier_skill_score']:.4f}")
    print(f"  ECE: {all_metrics['ece']:.4f}")
    
    print("\nClassification Metrics:")
    print(f"  Sensitivity: {all_metrics['sensitivity']:.4f}")
    print(f"  Specificity: {all_metrics['specificity']:.4f}")
    print(f"  PPV: {all_metrics['ppv']:.4f}")
    print(f"  F1 Score: {all_metrics['f1_score']:.4f}")
    
    print("\nClinical Utility:")
    print(f"  Net Benefit: {all_metrics['net_benefit']:.4f}")
    
    print("\n=== Optimal Threshold ===")
    optimal = metrics_calc.find_optimal_threshold(y_true, y_proba, method='youden')
    print(f"Optimal threshold (Youden): {optimal:.4f}")
    
    print("\n=== Bootstrap CI for AUC ===")
    point, lower, upper = metrics_calc.bootstrap_ci(
        y_true, y_proba, roc_auc_score, n_bootstrap=500
    )
    print(f"AUC-ROC: {point:.4f} (95% CI: {lower:.4f} - {upper:.4f})")
