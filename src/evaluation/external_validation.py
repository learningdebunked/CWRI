"""
External Validation Framework for CVD Risk Prediction.
Implements rigorous validation protocols including external cohort validation,
transportability analysis, and clinical risk score comparison.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from sklearn.calibration import calibration_curve
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExternalValidationFramework:
    """
    Comprehensive external validation for CVD risk models.
    Follows TRIPOD guidelines for prediction model validation.
    """
    
    def __init__(self):
        """Initialize validation framework."""
        self.validation_results = {}
        self.transportability_results = {}
    
    def validate_on_external_cohort(
        self,
        model: Any,
        X_external: np.ndarray,
        y_external: np.ndarray,
        cohort_name: str = "external",
        feature_names: List[str] = None
    ) -> Dict[str, Any]:
        """
        Validate model on external cohort.
        
        Args:
            model: Trained prediction model
            X_external: External cohort features
            y_external: External cohort outcomes
            cohort_name: Name of external cohort
            feature_names: Feature names
        
        Returns:
            Dictionary with validation results
        """
        logger.info(f"Validating on external cohort: {cohort_name}")
        
        # Get predictions
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_external)[:, 1]
        else:
            y_proba = model.predict(X_external)
        
        y_pred = (y_proba >= 0.5).astype(int)
        
        # Discrimination metrics
        discrimination = self._calculate_discrimination(y_external, y_proba)
        
        # Calibration metrics
        calibration = self._calculate_calibration(y_external, y_proba)
        
        # Clinical utility
        clinical_utility = self._calculate_clinical_utility(y_external, y_proba)
        
        # Bootstrap confidence intervals
        ci_results = self._bootstrap_confidence_intervals(y_external, y_proba)
        
        # Subgroup performance
        subgroup_results = {}
        
        results = {
            'cohort': cohort_name,
            'n_samples': len(y_external),
            'n_events': int(y_external.sum()),
            'event_rate': float(y_external.mean()),
            'discrimination': discrimination,
            'calibration': calibration,
            'clinical_utility': clinical_utility,
            'confidence_intervals': ci_results,
            'subgroup_analysis': subgroup_results
        }
        
        self.validation_results[cohort_name] = results
        
        logger.info(f"External validation complete. AUC: {discrimination['auc_roc']:.4f}")
        
        return results
    
    def _calculate_discrimination(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Dict[str, float]:
        """Calculate discrimination metrics."""
        return {
            'auc_roc': roc_auc_score(y_true, y_proba),
            'auc_pr': average_precision_score(y_true, y_proba),
            'discrimination_slope': y_proba[y_true == 1].mean() - y_proba[y_true == 0].mean()
        }
    
    def _calculate_calibration(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bins: int = 10
    ) -> Dict[str, Any]:
        """Calculate calibration metrics."""
        # Brier score
        brier = brier_score_loss(y_true, y_proba)
        
        # Calibration curve
        prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins)
        
        # Expected Calibration Error
        bin_counts = np.histogram(y_proba, bins=n_bins, range=(0, 1))[0]
        bin_weights = bin_counts / len(y_proba)
        
        ece = 0
        for i in range(min(len(prob_true), len(bin_weights))):
            ece += bin_weights[i] * abs(prob_true[i] - prob_pred[i])
        
        # Calibration slope and intercept
        from sklearn.linear_model import LogisticRegression
        log_odds = np.log(np.clip(y_proba, 1e-10, 1-1e-10) / 
                         np.clip(1 - y_proba, 1e-10, 1-1e-10))
        
        lr = LogisticRegression(fit_intercept=True, solver='lbfgs')
        lr.fit(log_odds.reshape(-1, 1), y_true)
        
        cal_slope = lr.coef_[0][0]
        cal_intercept = lr.intercept_[0]
        
        return {
            'brier_score': brier,
            'ece': ece,
            'calibration_slope': cal_slope,
            'calibration_intercept': cal_intercept,
            'calibration_curve': {
                'predicted': prob_pred.tolist(),
                'observed': prob_true.tolist()
            }
        }
    
    def _calculate_clinical_utility(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        thresholds: List[float] = [0.05, 0.075, 0.10, 0.15, 0.20]
    ) -> Dict[str, Any]:
        """Calculate clinical utility metrics."""
        n = len(y_true)
        prevalence = y_true.mean()
        
        utility_by_threshold = {}
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            
            tp = ((y_pred == 1) & (y_true == 1)).sum()
            fp = ((y_pred == 1) & (y_true == 0)).sum()
            fn = ((y_pred == 0) & (y_true == 1)).sum()
            tn = ((y_pred == 0) & (y_true == 0)).sum()
            
            # Net benefit
            odds = threshold / (1 - threshold)
            net_benefit = (tp / n) - (fp / n) * odds
            
            # Treat all net benefit
            treat_all_nb = prevalence - (1 - prevalence) * odds
            
            # Number needed to screen
            nns = n / tp if tp > 0 else float('inf')
            
            utility_by_threshold[threshold] = {
                'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
                'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
                'ppv': tp / (tp + fp) if (tp + fp) > 0 else 0,
                'npv': tn / (tn + fn) if (tn + fn) > 0 else 0,
                'net_benefit': net_benefit,
                'treat_all_net_benefit': treat_all_nb,
                'nns': nns
            }
        
        return utility_by_threshold
    
    def _bootstrap_confidence_intervals(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bootstrap: int = 1000,
        ci_level: float = 0.95
    ) -> Dict[str, Dict[str, float]]:
        """Calculate bootstrap confidence intervals."""
        n = len(y_true)
        alpha = (1 - ci_level) / 2
        
        auc_bootstrap = []
        brier_bootstrap = []
        
        for _ in range(n_bootstrap):
            idx = np.random.choice(n, n, replace=True)
            
            try:
                auc_bootstrap.append(roc_auc_score(y_true[idx], y_proba[idx]))
                brier_bootstrap.append(brier_score_loss(y_true[idx], y_proba[idx]))
            except:
                continue
        
        return {
            'auc_roc': {
                'point': roc_auc_score(y_true, y_proba),
                'lower': np.percentile(auc_bootstrap, alpha * 100),
                'upper': np.percentile(auc_bootstrap, (1 - alpha) * 100)
            },
            'brier_score': {
                'point': brier_score_loss(y_true, y_proba),
                'lower': np.percentile(brier_bootstrap, alpha * 100),
                'upper': np.percentile(brier_bootstrap, (1 - alpha) * 100)
            }
        }
    
    def compare_with_clinical_scores(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        clinical_data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compare ML model with established clinical risk scores.
        
        Args:
            model: ML model
            X: Features
            y: Outcomes
            clinical_data: Data for clinical score calculation
        
        Returns:
            DataFrame with comparison results
        """
        from ..models.clinical_risk_scores import (
            FraminghamRiskScore, ASCVDPooledCohort, RiskScoreComparison
        )
        
        # Get ML predictions
        if hasattr(model, 'predict_proba'):
            ml_proba = model.predict_proba(X)[:, 1]
        else:
            ml_proba = model.predict(X)
        
        # Calculate clinical scores
        framingham = FraminghamRiskScore()
        ascvd = ASCVDPooledCohort()
        
        comparison = RiskScoreComparison()
        prepared_data = comparison.prepare_data_for_clinical_scores(clinical_data)
        
        results = []
        
        # ML Model
        ml_auc = roc_auc_score(y, ml_proba)
        ml_brier = brier_score_loss(y, ml_proba)
        results.append({
            'Model': 'ML Model (Behavioral + Clinical)',
            'AUC-ROC': ml_auc,
            'Brier Score': ml_brier,
            'Type': 'ML'
        })
        
        # Framingham
        try:
            fram_proba = framingham.calculate_risk(prepared_data)
            fram_auc = roc_auc_score(y, fram_proba)
            fram_brier = brier_score_loss(y, fram_proba)
            results.append({
                'Model': 'Framingham Risk Score',
                'AUC-ROC': fram_auc,
                'Brier Score': fram_brier,
                'Type': 'Clinical'
            })
            
            # NRI and IDI
            nri = comparison.net_reclassification_improvement(y, fram_proba, ml_proba)
            idi = comparison.integrated_discrimination_improvement(y, fram_proba, ml_proba)
            
            results[-1]['NRI vs ML'] = -nri['NRI']  # Negative because comparing to ML
            results[0]['NRI vs Framingham'] = nri['NRI']
            results[0]['IDI vs Framingham'] = idi['IDI']
            
        except Exception as e:
            logger.warning(f"Could not calculate Framingham: {e}")
        
        # ASCVD
        try:
            ascvd_proba = ascvd.calculate_risk(prepared_data)
            ascvd_auc = roc_auc_score(y, ascvd_proba)
            ascvd_brier = brier_score_loss(y, ascvd_proba)
            results.append({
                'Model': 'ASCVD Pooled Cohort',
                'AUC-ROC': ascvd_auc,
                'Brier Score': ascvd_brier,
                'Type': 'Clinical'
            })
        except Exception as e:
            logger.warning(f"Could not calculate ASCVD: {e}")
        
        return pd.DataFrame(results)
    
    def transportability_analysis(
        self,
        model: Any,
        X_source: np.ndarray,
        y_source: np.ndarray,
        X_target: np.ndarray,
        y_target: np.ndarray,
        source_name: str = "development",
        target_name: str = "external"
    ) -> Dict[str, Any]:
        """
        Analyze model transportability between populations.
        
        Args:
            model: Trained model
            X_source: Source population features
            y_source: Source population outcomes
            X_target: Target population features
            y_target: Target population outcomes
            source_name: Name of source population
            target_name: Name of target population
        
        Returns:
            Dictionary with transportability analysis
        """
        logger.info(f"Analyzing transportability: {source_name} -> {target_name}")
        
        # Performance in source
        y_proba_source = model.predict_proba(X_source)[:, 1]
        auc_source = roc_auc_score(y_source, y_proba_source)
        
        # Performance in target
        y_proba_target = model.predict_proba(X_target)[:, 1]
        auc_target = roc_auc_score(y_target, y_proba_target)
        
        # Performance drop
        auc_drop = auc_source - auc_target
        relative_drop = auc_drop / auc_source if auc_source > 0 else 0
        
        # Covariate shift analysis
        covariate_shift = self._analyze_covariate_shift(X_source, X_target)
        
        # Outcome shift
        outcome_shift = {
            'source_prevalence': float(y_source.mean()),
            'target_prevalence': float(y_target.mean()),
            'prevalence_ratio': y_target.mean() / y_source.mean() if y_source.mean() > 0 else 0
        }
        
        # Calibration comparison
        cal_source = self._calculate_calibration(y_source, y_proba_source)
        cal_target = self._calculate_calibration(y_target, y_proba_target)
        
        results = {
            'source': source_name,
            'target': target_name,
            'performance': {
                'auc_source': auc_source,
                'auc_target': auc_target,
                'auc_drop': auc_drop,
                'relative_drop': relative_drop
            },
            'covariate_shift': covariate_shift,
            'outcome_shift': outcome_shift,
            'calibration_comparison': {
                'source_slope': cal_source['calibration_slope'],
                'target_slope': cal_target['calibration_slope'],
                'source_ece': cal_source['ece'],
                'target_ece': cal_target['ece']
            },
            'transportability_index': 1 - relative_drop
        }
        
        self.transportability_results[f"{source_name}_to_{target_name}"] = results
        
        return results
    
    def _analyze_covariate_shift(
        self,
        X_source: np.ndarray,
        X_target: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze covariate shift between populations."""
        # Standardized mean differences
        source_means = X_source.mean(axis=0)
        source_stds = X_source.std(axis=0)
        target_means = X_target.mean(axis=0)
        
        # Avoid division by zero
        source_stds = np.where(source_stds == 0, 1, source_stds)
        
        smd = (target_means - source_means) / source_stds
        
        # Maximum Mean Discrepancy (simplified)
        mmd = np.mean((source_means - target_means) ** 2)
        
        return {
            'max_smd': float(np.max(np.abs(smd))),
            'mean_smd': float(np.mean(np.abs(smd))),
            'n_features_smd_gt_0.1': int(np.sum(np.abs(smd) > 0.1)),
            'mmd': float(mmd)
        }
    
    def generate_validation_report(self) -> str:
        """Generate comprehensive validation report."""
        report = []
        report.append("=" * 70)
        report.append("EXTERNAL VALIDATION REPORT")
        report.append("=" * 70)
        
        for cohort_name, results in self.validation_results.items():
            report.append(f"\n## Cohort: {cohort_name}")
            report.append(f"N = {results['n_samples']}, Events = {results['n_events']} ({results['event_rate']:.1%})")
            
            report.append("\n### Discrimination")
            disc = results['discrimination']
            ci = results['confidence_intervals']['auc_roc']
            report.append(f"AUC-ROC: {disc['auc_roc']:.4f} (95% CI: {ci['lower']:.4f}-{ci['upper']:.4f})")
            report.append(f"AUC-PR: {disc['auc_pr']:.4f}")
            
            report.append("\n### Calibration")
            cal = results['calibration']
            report.append(f"Brier Score: {cal['brier_score']:.4f}")
            report.append(f"Calibration Slope: {cal['calibration_slope']:.4f}")
            report.append(f"ECE: {cal['ece']:.4f}")
            
            report.append("\n### Clinical Utility at Key Thresholds")
            for thresh, util in results['clinical_utility'].items():
                report.append(f"  Threshold {thresh:.0%}: Sens={util['sensitivity']:.2f}, "
                            f"Spec={util['specificity']:.2f}, NB={util['net_benefit']:.4f}")
        
        if self.transportability_results:
            report.append("\n" + "=" * 70)
            report.append("TRANSPORTABILITY ANALYSIS")
            report.append("=" * 70)
            
            for name, results in self.transportability_results.items():
                report.append(f"\n## {results['source']} -> {results['target']}")
                perf = results['performance']
                report.append(f"AUC Source: {perf['auc_source']:.4f}")
                report.append(f"AUC Target: {perf['auc_target']:.4f}")
                report.append(f"Performance Drop: {perf['auc_drop']:.4f} ({perf['relative_drop']:.1%})")
                report.append(f"Transportability Index: {results['transportability_index']:.4f}")
        
        return "\n".join(report)


if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    # Generate test data
    X, y = make_classification(
        n_samples=3000,
        n_features=20,
        n_informative=10,
        random_state=42
    )
    
    # Split into development and external
    X_dev, X_ext, y_dev, y_ext = train_test_split(X, y, test_size=0.3, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    
    print("=== External Validation Test ===")
    
    # Validate
    validator = ExternalValidationFramework()
    
    # Internal validation
    internal_results = validator.validate_on_external_cohort(
        model, X_val, y_val, "internal_validation"
    )
    
    # External validation
    external_results = validator.validate_on_external_cohort(
        model, X_ext, y_ext, "external_cohort"
    )
    
    # Transportability
    transport_results = validator.transportability_analysis(
        model, X_dev, y_dev, X_ext, y_ext,
        "development", "external"
    )
    
    # Generate report
    print(validator.generate_validation_report())
