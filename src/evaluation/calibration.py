"""
Model Calibration Assessment Module.

Implements calibration metrics and visualization for CVD risk prediction models:
- Hosmer-Lemeshow test
- Calibration plots (reliability diagrams)
- Expected Calibration Error (ECE)
- Calibration-in-the-large and calibration slope
- Spiegelhalter's z-test
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CalibrationMetrics:
    """
    Comprehensive calibration assessment for risk prediction models.
    """
    
    def __init__(self, n_bins: int = 10):
        """
        Initialize calibration metrics calculator.
        
        Args:
            n_bins: Number of bins for calibration assessment
        """
        self.n_bins = n_bins
    
    def hosmer_lemeshow_test(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_groups: int = 10
    ) -> Dict[str, float]:
        """
        Perform Hosmer-Lemeshow goodness-of-fit test.
        
        Tests whether observed event rates match predicted probabilities
        across risk deciles.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            n_groups: Number of groups (typically 10 for deciles)
            
        Returns:
            Dictionary with test statistic, p-value, and group statistics
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        # Create groups based on predicted probability quantiles
        try:
            groups = pd.qcut(y_prob, n_groups, labels=False, duplicates='drop')
        except ValueError:
            # If not enough unique values, use fewer groups
            groups = pd.qcut(y_prob, min(n_groups, len(np.unique(y_prob))), 
                           labels=False, duplicates='drop')
        
        n_actual_groups = len(np.unique(groups))
        
        # Calculate observed and expected for each group
        observed_events = []
        expected_events = []
        observed_non_events = []
        expected_non_events = []
        group_sizes = []
        mean_predicted = []
        mean_observed = []
        
        for g in range(n_actual_groups):
            mask = groups == g
            n_g = mask.sum()
            
            if n_g == 0:
                continue
            
            group_sizes.append(n_g)
            
            # Observed
            o1 = y_true[mask].sum()  # Events
            o0 = n_g - o1  # Non-events
            observed_events.append(o1)
            observed_non_events.append(o0)
            
            # Expected
            e1 = y_prob[mask].sum()  # Expected events
            e0 = n_g - e1  # Expected non-events
            expected_events.append(e1)
            expected_non_events.append(e0)
            
            mean_predicted.append(y_prob[mask].mean())
            mean_observed.append(y_true[mask].mean())
        
        observed_events = np.array(observed_events)
        expected_events = np.array(expected_events)
        observed_non_events = np.array(observed_non_events)
        expected_non_events = np.array(expected_non_events)
        
        # Calculate chi-square statistic
        # H-L statistic = sum((O-E)^2 / E) for events and non-events
        chi_sq = 0
        for o1, e1, o0, e0 in zip(observed_events, expected_events, 
                                   observed_non_events, expected_non_events):
            if e1 > 0:
                chi_sq += (o1 - e1) ** 2 / e1
            if e0 > 0:
                chi_sq += (o0 - e0) ** 2 / e0
        
        # Degrees of freedom = n_groups - 2
        df = n_actual_groups - 2
        df = max(df, 1)
        
        # P-value from chi-square distribution
        p_value = 1 - stats.chi2.cdf(chi_sq, df)
        
        return {
            'statistic': chi_sq,
            'p_value': p_value,
            'degrees_of_freedom': df,
            'n_groups': n_actual_groups,
            'is_calibrated': p_value > 0.05,  # Null: model is calibrated
            'group_statistics': pd.DataFrame({
                'group': range(len(group_sizes)),
                'n': group_sizes,
                'mean_predicted': mean_predicted,
                'mean_observed': mean_observed,
                'observed_events': observed_events,
                'expected_events': expected_events
            })
        }
    
    def expected_calibration_error(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = None,
        strategy: str = 'uniform'
    ) -> Dict[str, float]:
        """
        Calculate Expected Calibration Error (ECE).
        
        ECE measures the average absolute difference between predicted
        probabilities and observed frequencies.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            n_bins: Number of bins
            strategy: 'uniform' for equal-width bins, 'quantile' for equal-size bins
            
        Returns:
            Dictionary with ECE and related metrics
        """
        if n_bins is None:
            n_bins = self.n_bins
        
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        if strategy == 'uniform':
            bins = np.linspace(0, 1, n_bins + 1)
            bin_indices = np.digitize(y_prob, bins[1:-1])
        else:  # quantile
            try:
                bins = np.percentile(y_prob, np.linspace(0, 100, n_bins + 1))
                bin_indices = np.digitize(y_prob, bins[1:-1])
            except:
                bins = np.linspace(0, 1, n_bins + 1)
                bin_indices = np.digitize(y_prob, bins[1:-1])
        
        ece = 0
        mce = 0  # Maximum Calibration Error
        bin_stats = []
        
        for i in range(n_bins):
            mask = bin_indices == i
            n_bin = mask.sum()
            
            if n_bin > 0:
                avg_predicted = y_prob[mask].mean()
                avg_observed = y_true[mask].mean()
                
                bin_error = abs(avg_predicted - avg_observed)
                ece += (n_bin / len(y_true)) * bin_error
                mce = max(mce, bin_error)
                
                bin_stats.append({
                    'bin': i,
                    'n': n_bin,
                    'avg_predicted': avg_predicted,
                    'avg_observed': avg_observed,
                    'calibration_error': bin_error
                })
        
        return {
            'ece': ece,
            'mce': mce,
            'n_bins': n_bins,
            'bin_statistics': pd.DataFrame(bin_stats) if bin_stats else pd.DataFrame()
        }
    
    def calibration_slope_intercept(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate calibration-in-the-large (intercept) and calibration slope.
        
        - Calibration-in-the-large: Tests if mean predicted = mean observed
        - Calibration slope: Should be 1 for perfect calibration
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            
        Returns:
            Dictionary with calibration metrics
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        # Calibration-in-the-large
        mean_predicted = y_prob.mean()
        mean_observed = y_true.mean()
        calibration_in_large = mean_observed - mean_predicted
        
        # Calibration slope via logistic regression
        # Regress outcome on log-odds of predictions
        log_odds = np.log(y_prob / (1 - y_prob + 1e-10) + 1e-10)
        log_odds = np.clip(log_odds, -10, 10)  # Clip extreme values
        
        # Fit logistic regression
        lr = LogisticRegression(fit_intercept=True, solver='lbfgs', max_iter=1000)
        lr.fit(log_odds.reshape(-1, 1), y_true)
        
        slope = lr.coef_[0][0]
        intercept = lr.intercept_[0]
        
        # Confidence intervals via bootstrap
        n_bootstrap = 200
        slopes = []
        intercepts = []
        
        for _ in range(n_bootstrap):
            idx = np.random.choice(len(y_true), len(y_true), replace=True)
            try:
                lr_boot = LogisticRegression(fit_intercept=True, solver='lbfgs', max_iter=500)
                lr_boot.fit(log_odds[idx].reshape(-1, 1), y_true[idx])
                slopes.append(lr_boot.coef_[0][0])
                intercepts.append(lr_boot.intercept_[0])
            except:
                continue
        
        slope_ci = (np.percentile(slopes, 2.5), np.percentile(slopes, 97.5)) if slopes else (np.nan, np.nan)
        intercept_ci = (np.percentile(intercepts, 2.5), np.percentile(intercepts, 97.5)) if intercepts else (np.nan, np.nan)
        
        return {
            'calibration_in_large': calibration_in_large,
            'mean_predicted': mean_predicted,
            'mean_observed': mean_observed,
            'calibration_slope': slope,
            'calibration_intercept': intercept,
            'slope_ci_lower': slope_ci[0],
            'slope_ci_upper': slope_ci[1],
            'intercept_ci_lower': intercept_ci[0],
            'intercept_ci_upper': intercept_ci[1],
            'is_well_calibrated': abs(slope - 1) < 0.2 and abs(intercept) < 0.2
        }
    
    def spiegelhalter_z_test(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, float]:
        """
        Spiegelhalter's z-test for calibration.
        
        Tests whether the sum of (y - p)(1 - 2p) differs from zero.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            
        Returns:
            Dictionary with z-statistic and p-value
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        # Calculate test statistic
        residuals = y_true - y_prob
        weights = 1 - 2 * y_prob
        
        numerator = np.sum(residuals * weights)
        denominator = np.sqrt(np.sum(y_prob * (1 - y_prob) * weights ** 2))
        
        if denominator == 0:
            z_stat = 0
        else:
            z_stat = numerator / denominator
        
        # Two-sided p-value
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        
        return {
            'z_statistic': z_stat,
            'p_value': p_value,
            'is_calibrated': p_value > 0.05
        }
    
    def brier_score_decomposition(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, float]:
        """
        Decompose Brier score into reliability, resolution, and uncertainty.
        
        Brier = Reliability - Resolution + Uncertainty
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            
        Returns:
            Dictionary with Brier score components
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        # Overall Brier score
        brier = np.mean((y_prob - y_true) ** 2)
        
        # Uncertainty (variance of outcomes)
        base_rate = y_true.mean()
        uncertainty = base_rate * (1 - base_rate)
        
        # Bin predictions
        try:
            bins = pd.qcut(y_prob, self.n_bins, labels=False, duplicates='drop')
        except:
            bins = pd.cut(y_prob, self.n_bins, labels=False)
        
        n_bins = len(np.unique(bins[~np.isnan(bins)]))
        
        reliability = 0
        resolution = 0
        
        for b in range(n_bins):
            mask = bins == b
            n_b = mask.sum()
            
            if n_b > 0:
                mean_pred = y_prob[mask].mean()
                mean_obs = y_true[mask].mean()
                
                # Reliability: weighted average of (mean_pred - mean_obs)^2
                reliability += (n_b / len(y_true)) * (mean_pred - mean_obs) ** 2
                
                # Resolution: weighted average of (mean_obs - base_rate)^2
                resolution += (n_b / len(y_true)) * (mean_obs - base_rate) ** 2
        
        return {
            'brier_score': brier,
            'reliability': reliability,
            'resolution': resolution,
            'uncertainty': uncertainty,
            'brier_skill_score': 1 - brier / uncertainty if uncertainty > 0 else 0
        }
    
    def get_calibration_curve_data(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = None,
        strategy: str = 'uniform'
    ) -> pd.DataFrame:
        """
        Get data for plotting calibration curve.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            n_bins: Number of bins
            strategy: Binning strategy
            
        Returns:
            DataFrame with calibration curve data
        """
        if n_bins is None:
            n_bins = self.n_bins
        
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        if strategy == 'uniform':
            bins = np.linspace(0, 1, n_bins + 1)
        else:
            bins = np.percentile(y_prob, np.linspace(0, 100, n_bins + 1))
        
        bin_centers = []
        observed_freq = []
        bin_counts = []
        ci_lower = []
        ci_upper = []
        
        for i in range(n_bins):
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
            if i == n_bins - 1:  # Include right edge for last bin
                mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
            
            n_bin = mask.sum()
            
            if n_bin > 0:
                bin_centers.append(y_prob[mask].mean())
                obs_rate = y_true[mask].mean()
                observed_freq.append(obs_rate)
                bin_counts.append(n_bin)
                
                # Wilson confidence interval
                z = 1.96
                p = obs_rate
                n = n_bin
                denominator = 1 + z**2 / n
                center = (p + z**2 / (2*n)) / denominator
                margin = z * np.sqrt((p * (1-p) + z**2 / (4*n)) / n) / denominator
                ci_lower.append(max(0, center - margin))
                ci_upper.append(min(1, center + margin))
        
        return pd.DataFrame({
            'mean_predicted': bin_centers,
            'observed_frequency': observed_freq,
            'count': bin_counts,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper
        })
    
    def comprehensive_calibration_report(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        model_name: str = "Model"
    ) -> Dict[str, Any]:
        """
        Generate comprehensive calibration report.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            model_name: Name of the model
            
        Returns:
            Dictionary with all calibration metrics
        """
        hl_test = self.hosmer_lemeshow_test(y_true, y_prob)
        ece_metrics = self.expected_calibration_error(y_true, y_prob)
        slope_intercept = self.calibration_slope_intercept(y_true, y_prob)
        spiegelhalter = self.spiegelhalter_z_test(y_true, y_prob)
        brier_decomp = self.brier_score_decomposition(y_true, y_prob)
        curve_data = self.get_calibration_curve_data(y_true, y_prob)
        
        return {
            'model_name': model_name,
            'hosmer_lemeshow': hl_test,
            'expected_calibration_error': ece_metrics,
            'calibration_slope_intercept': slope_intercept,
            'spiegelhalter_test': spiegelhalter,
            'brier_decomposition': brier_decomp,
            'calibration_curve_data': curve_data,
            'summary': {
                'ece': ece_metrics['ece'],
                'calibration_slope': slope_intercept['calibration_slope'],
                'hl_p_value': hl_test['p_value'],
                'brier_score': brier_decomp['brier_score'],
                'is_well_calibrated': (
                    hl_test['is_calibrated'] and 
                    slope_intercept['is_well_calibrated']
                )
            }
        }


class CalibrationRecalibrator:
    """
    Recalibrate model predictions using various methods.
    """
    
    def __init__(self):
        self.method = None
        self.calibrator = None
        self.is_fitted = False
    
    def fit_platt_scaling(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> 'CalibrationRecalibrator':
        """
        Fit Platt scaling (logistic regression on predictions).
        """
        self.method = 'platt'
        log_odds = np.log(y_prob / (1 - y_prob + 1e-10) + 1e-10)
        log_odds = np.clip(log_odds, -10, 10)
        
        self.calibrator = LogisticRegression(fit_intercept=True, solver='lbfgs')
        self.calibrator.fit(log_odds.reshape(-1, 1), y_true)
        self.is_fitted = True
        
        return self
    
    def fit_isotonic(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> 'CalibrationRecalibrator':
        """
        Fit isotonic regression calibration.
        """
        self.method = 'isotonic'
        self.calibrator = IsotonicRegression(out_of_bounds='clip')
        self.calibrator.fit(y_prob, y_true)
        self.is_fitted = True
        
        return self
    
    def fit_beta_calibration(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> 'CalibrationRecalibrator':
        """
        Fit beta calibration (3-parameter).
        """
        self.method = 'beta'
        
        # Transform to logit space
        y_prob_clipped = np.clip(y_prob, 1e-10, 1 - 1e-10)
        logit = np.log(y_prob_clipped / (1 - y_prob_clipped))
        neg_logit = -logit
        
        # Fit logistic regression with both features
        X = np.column_stack([logit, neg_logit])
        self.calibrator = LogisticRegression(fit_intercept=True, solver='lbfgs')
        self.calibrator.fit(X, y_true)
        self.is_fitted = True
        
        return self
    
    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        """
        Apply calibration to predictions.
        """
        if not self.is_fitted:
            raise ValueError("Calibrator must be fitted first")
        
        y_prob = np.asarray(y_prob)
        
        if self.method == 'platt':
            log_odds = np.log(y_prob / (1 - y_prob + 1e-10) + 1e-10)
            log_odds = np.clip(log_odds, -10, 10)
            return self.calibrator.predict_proba(log_odds.reshape(-1, 1))[:, 1]
        
        elif self.method == 'isotonic':
            return self.calibrator.transform(y_prob)
        
        elif self.method == 'beta':
            y_prob_clipped = np.clip(y_prob, 1e-10, 1 - 1e-10)
            logit = np.log(y_prob_clipped / (1 - y_prob_clipped))
            neg_logit = -logit
            X = np.column_stack([logit, neg_logit])
            return self.calibrator.predict_proba(X)[:, 1]
        
        return y_prob


def compare_calibration(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    n_bins: int = 10
) -> pd.DataFrame:
    """
    Compare calibration across multiple models.
    
    Args:
        y_true: True binary outcomes
        predictions: Dictionary of model_name -> predicted probabilities
        n_bins: Number of bins for calibration
        
    Returns:
        DataFrame comparing calibration metrics
    """
    metrics = CalibrationMetrics(n_bins=n_bins)
    results = []
    
    for model_name, y_prob in predictions.items():
        report = metrics.comprehensive_calibration_report(y_true, y_prob, model_name)
        
        results.append({
            'Model': model_name,
            'ECE': report['summary']['ece'],
            'Calibration Slope': report['summary']['calibration_slope'],
            'H-L p-value': report['summary']['hl_p_value'],
            'Brier Score': report['summary']['brier_score'],
            'Well Calibrated': report['summary']['is_well_calibrated']
        })
    
    return pd.DataFrame(results)
