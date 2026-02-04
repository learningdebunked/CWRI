"""
Subgroup Analysis Module for CVD Risk Prediction.

Implements stratified model evaluation across demographic and clinical subgroups
to assess model fairness and performance heterogeneity.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SubgroupAnalyzer:
    """
    Analyze model performance across demographic and clinical subgroups.
    
    Supports analysis by:
    - Age groups
    - Sex
    - Ethnicity
    - Socioeconomic status
    - Clinical risk categories
    - Custom subgroups
    """
    
    def __init__(self):
        self.results = []
    
    def define_age_groups(
        self,
        ages: np.ndarray,
        bins: List[int] = None,
        labels: List[str] = None
    ) -> np.ndarray:
        """
        Define age groups from continuous age values.
        
        Args:
            ages: Array of ages
            bins: Age bin boundaries
            labels: Labels for age groups
            
        Returns:
            Array of age group labels
        """
        if bins is None:
            bins = [0, 45, 55, 65, 75, 100]
        if labels is None:
            labels = ['<45', '45-54', '55-64', '65-74', '≥75']
        
        return pd.cut(ages, bins=bins, labels=labels, include_lowest=True)
    
    def define_risk_groups(
        self,
        risk_scores: np.ndarray,
        thresholds: List[float] = None,
        labels: List[str] = None
    ) -> np.ndarray:
        """
        Define risk groups from predicted probabilities.
        
        Args:
            risk_scores: Predicted risk probabilities
            thresholds: Risk category thresholds
            labels: Labels for risk groups
            
        Returns:
            Array of risk group labels
        """
        if thresholds is None:
            thresholds = [0, 0.05, 0.10, 0.20, 1.0]
        if labels is None:
            labels = ['Low (<5%)', 'Borderline (5-10%)', 
                     'Intermediate (10-20%)', 'High (≥20%)']
        
        return pd.cut(risk_scores, bins=thresholds, labels=labels, include_lowest=True)
    
    def evaluate_subgroup(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        subgroup_name: str,
        model_name: str = "Model"
    ) -> Dict[str, Any]:
        """
        Evaluate model performance for a single subgroup.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            subgroup_name: Name of the subgroup
            model_name: Name of the model
            
        Returns:
            Dictionary with performance metrics
        """
        n = len(y_true)
        n_events = y_true.sum()
        prevalence = y_true.mean()
        
        metrics = {
            'subgroup': subgroup_name,
            'model': model_name,
            'n': n,
            'n_events': int(n_events),
            'prevalence': prevalence
        }
        
        # Only calculate metrics if we have both classes
        if n_events > 0 and n_events < n:
            try:
                metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
            except:
                metrics['auc_roc'] = np.nan
            
            try:
                metrics['auc_pr'] = average_precision_score(y_true, y_prob)
            except:
                metrics['auc_pr'] = np.nan
            
            metrics['brier_score'] = brier_score_loss(y_true, y_prob)
            
            # Calibration-in-the-large
            metrics['mean_predicted'] = y_prob.mean()
            metrics['calibration_in_large'] = prevalence - y_prob.mean()
        else:
            metrics['auc_roc'] = np.nan
            metrics['auc_pr'] = np.nan
            metrics['brier_score'] = np.nan
            metrics['mean_predicted'] = y_prob.mean()
            metrics['calibration_in_large'] = np.nan
        
        return metrics
    
    def analyze_by_subgroups(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        subgroup_variable: np.ndarray,
        subgroup_name: str = "Subgroup",
        model_name: str = "Model"
    ) -> pd.DataFrame:
        """
        Analyze model performance across all levels of a subgroup variable.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            subgroup_variable: Array defining subgroup membership
            subgroup_name: Name of the subgroup variable
            model_name: Name of the model
            
        Returns:
            DataFrame with performance metrics for each subgroup
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        results = []
        
        # Overall performance
        overall = self.evaluate_subgroup(y_true, y_prob, "Overall", model_name)
        overall['subgroup_variable'] = subgroup_name
        results.append(overall)
        
        # Performance by subgroup
        unique_groups = np.unique(subgroup_variable[~pd.isna(subgroup_variable)])
        
        for group in unique_groups:
            mask = subgroup_variable == group
            if mask.sum() > 10:  # Minimum sample size
                group_metrics = self.evaluate_subgroup(
                    y_true[mask], 
                    y_prob[mask], 
                    str(group),
                    model_name
                )
                group_metrics['subgroup_variable'] = subgroup_name
                results.append(group_metrics)
        
        df = pd.DataFrame(results)
        self.results.extend(results)
        
        return df
    
    def analyze_multiple_subgroups(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        subgroup_dict: Dict[str, np.ndarray],
        model_name: str = "Model"
    ) -> pd.DataFrame:
        """
        Analyze model performance across multiple subgroup variables.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            subgroup_dict: Dictionary of subgroup_name -> subgroup_variable
            model_name: Name of the model
            
        Returns:
            DataFrame with performance metrics for all subgroups
        """
        all_results = []
        
        for subgroup_name, subgroup_var in subgroup_dict.items():
            df = self.analyze_by_subgroups(
                y_true, y_prob, subgroup_var, subgroup_name, model_name
            )
            all_results.append(df)
        
        return pd.concat(all_results, ignore_index=True)
    
    def compare_models_by_subgroup(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        subgroup_variable: np.ndarray,
        subgroup_name: str = "Subgroup"
    ) -> pd.DataFrame:
        """
        Compare multiple models across subgroups.
        
        Args:
            y_true: True binary outcomes
            predictions: Dictionary of model_name -> predicted probabilities
            subgroup_variable: Array defining subgroup membership
            subgroup_name: Name of the subgroup variable
            
        Returns:
            DataFrame with comparison results
        """
        all_results = []
        
        for model_name, y_prob in predictions.items():
            df = self.analyze_by_subgroups(
                y_true, y_prob, subgroup_variable, subgroup_name, model_name
            )
            all_results.append(df)
        
        return pd.concat(all_results, ignore_index=True)
    
    def calculate_fairness_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        protected_attribute: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Calculate fairness metrics across protected groups.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            protected_attribute: Protected attribute (e.g., sex, ethnicity)
            threshold: Classification threshold
            
        Returns:
            Dictionary with fairness metrics
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        y_pred = (y_prob >= threshold).astype(int)
        
        groups = np.unique(protected_attribute)
        
        if len(groups) != 2:
            logger.warning("Fairness metrics designed for binary protected attributes")
        
        group_metrics = {}
        
        for group in groups:
            mask = protected_attribute == group
            n = mask.sum()
            
            if n > 0:
                # True positive rate (sensitivity)
                tp = np.sum((y_pred[mask] == 1) & (y_true[mask] == 1))
                fn = np.sum((y_pred[mask] == 0) & (y_true[mask] == 1))
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
                
                # False positive rate
                fp = np.sum((y_pred[mask] == 1) & (y_true[mask] == 0))
                tn = np.sum((y_pred[mask] == 0) & (y_true[mask] == 0))
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                
                # Positive predictive value
                ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
                
                # Selection rate
                selection_rate = y_pred[mask].mean()
                
                group_metrics[str(group)] = {
                    'n': n,
                    'prevalence': y_true[mask].mean(),
                    'tpr': tpr,
                    'fpr': fpr,
                    'ppv': ppv,
                    'selection_rate': selection_rate
                }
        
        # Calculate fairness metrics between groups
        if len(groups) >= 2:
            g1, g2 = str(groups[0]), str(groups[1])
            
            # Demographic parity difference
            dp_diff = abs(
                group_metrics[g1]['selection_rate'] - 
                group_metrics[g2]['selection_rate']
            )
            
            # Equalized odds difference (max of TPR and FPR differences)
            tpr_diff = abs(group_metrics[g1]['tpr'] - group_metrics[g2]['tpr'])
            fpr_diff = abs(group_metrics[g1]['fpr'] - group_metrics[g2]['fpr'])
            eq_odds_diff = max(tpr_diff, fpr_diff)
            
            # Predictive parity difference
            ppv_diff = abs(group_metrics[g1]['ppv'] - group_metrics[g2]['ppv'])
            
            fairness_summary = {
                'demographic_parity_diff': dp_diff,
                'equalized_odds_diff': eq_odds_diff,
                'tpr_diff': tpr_diff,
                'fpr_diff': fpr_diff,
                'ppv_diff': ppv_diff,
                'is_fair_dp': dp_diff < 0.1,  # Common threshold
                'is_fair_eq_odds': eq_odds_diff < 0.1
            }
        else:
            fairness_summary = {}
        
        return {
            'group_metrics': group_metrics,
            'fairness_summary': fairness_summary
        }
    
    def stratified_calibration(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        subgroup_variable: np.ndarray,
        n_bins: int = 10
    ) -> pd.DataFrame:
        """
        Calculate calibration metrics stratified by subgroup.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            subgroup_variable: Subgroup variable
            n_bins: Number of calibration bins
            
        Returns:
            DataFrame with stratified calibration metrics
        """
        from src.evaluation.calibration import CalibrationMetrics
        
        metrics = CalibrationMetrics(n_bins=n_bins)
        results = []
        
        # Overall
        hl = metrics.hosmer_lemeshow_test(y_true, y_prob)
        ece = metrics.expected_calibration_error(y_true, y_prob)
        slope = metrics.calibration_slope_intercept(y_true, y_prob)
        
        results.append({
            'subgroup': 'Overall',
            'n': len(y_true),
            'hl_statistic': hl['statistic'],
            'hl_p_value': hl['p_value'],
            'ece': ece['ece'],
            'calibration_slope': slope['calibration_slope'],
            'calibration_intercept': slope['calibration_intercept']
        })
        
        # By subgroup
        for group in np.unique(subgroup_variable[~pd.isna(subgroup_variable)]):
            mask = subgroup_variable == group
            if mask.sum() > 50:  # Need enough samples for calibration
                y_t = y_true[mask]
                y_p = y_prob[mask]
                
                if y_t.sum() > 5 and y_t.sum() < len(y_t) - 5:
                    hl = metrics.hosmer_lemeshow_test(y_t, y_p)
                    ece = metrics.expected_calibration_error(y_t, y_p)
                    slope = metrics.calibration_slope_intercept(y_t, y_p)
                    
                    results.append({
                        'subgroup': str(group),
                        'n': len(y_t),
                        'hl_statistic': hl['statistic'],
                        'hl_p_value': hl['p_value'],
                        'ece': ece['ece'],
                        'calibration_slope': slope['calibration_slope'],
                        'calibration_intercept': slope['calibration_intercept']
                    })
        
        return pd.DataFrame(results)
    
    def generate_subgroup_report(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        demographics: pd.DataFrame,
        model_name: str = "Model"
    ) -> Dict[str, Any]:
        """
        Generate comprehensive subgroup analysis report.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            demographics: DataFrame with demographic variables
            model_name: Name of the model
            
        Returns:
            Dictionary with comprehensive subgroup analysis
        """
        report = {
            'model': model_name,
            'overall_n': len(y_true),
            'overall_events': int(y_true.sum()),
            'overall_prevalence': y_true.mean()
        }
        
        # Overall metrics
        if y_true.sum() > 0 and y_true.sum() < len(y_true):
            report['overall_auc'] = roc_auc_score(y_true, y_prob)
            report['overall_brier'] = brier_score_loss(y_true, y_prob)
        
        # Subgroup analyses
        subgroup_results = []
        
        # Age groups (if available)
        if 'age' in demographics.columns:
            age_groups = self.define_age_groups(demographics['age'].values)
            age_df = self.analyze_by_subgroups(
                y_true, y_prob, age_groups, 'Age Group', model_name
            )
            subgroup_results.append(age_df)
        
        # Sex (if available)
        if 'sex' in demographics.columns:
            sex_df = self.analyze_by_subgroups(
                y_true, y_prob, demographics['sex'].values, 'Sex', model_name
            )
            subgroup_results.append(sex_df)
            
            # Fairness metrics by sex
            report['fairness_by_sex'] = self.calculate_fairness_metrics(
                y_true, y_prob, demographics['sex'].values
            )
        
        # Ethnicity (if available)
        if 'ethnicity' in demographics.columns:
            eth_df = self.analyze_by_subgroups(
                y_true, y_prob, demographics['ethnicity'].values, 'Ethnicity', model_name
            )
            subgroup_results.append(eth_df)
        
        # Risk groups
        risk_groups = self.define_risk_groups(y_prob)
        risk_df = self.analyze_by_subgroups(
            y_true, y_prob, risk_groups, 'Risk Category', model_name
        )
        subgroup_results.append(risk_df)
        
        if subgroup_results:
            report['subgroup_performance'] = pd.concat(subgroup_results, ignore_index=True)
        
        return report


def create_subgroup_summary_table(
    results_df: pd.DataFrame,
    metric: str = 'auc_roc'
) -> pd.DataFrame:
    """
    Create summary table of subgroup performance.
    
    Args:
        results_df: DataFrame from subgroup analysis
        metric: Metric to summarize
        
    Returns:
        Pivoted summary table
    """
    # Filter to subgroup rows (not Overall)
    subgroup_df = results_df[results_df['subgroup'] != 'Overall'].copy()
    
    # Pivot table
    if 'model' in subgroup_df.columns:
        pivot = subgroup_df.pivot_table(
            values=metric,
            index='subgroup',
            columns='model',
            aggfunc='first'
        )
    else:
        pivot = subgroup_df.set_index('subgroup')[[metric]]
    
    return pivot


def identify_performance_gaps(
    results_df: pd.DataFrame,
    metric: str = 'auc_roc',
    threshold: float = 0.05
) -> pd.DataFrame:
    """
    Identify subgroups with significant performance gaps.
    
    Args:
        results_df: DataFrame from subgroup analysis
        metric: Metric to analyze
        threshold: Threshold for significant gap
        
    Returns:
        DataFrame with identified gaps
    """
    # Get overall performance
    overall = results_df[results_df['subgroup'] == 'Overall'][metric].values[0]
    
    # Calculate gaps
    gaps = []
    for _, row in results_df.iterrows():
        if row['subgroup'] != 'Overall':
            gap = overall - row[metric]
            if abs(gap) > threshold:
                gaps.append({
                    'subgroup': row['subgroup'],
                    'subgroup_variable': row.get('subgroup_variable', 'Unknown'),
                    f'{metric}_overall': overall,
                    f'{metric}_subgroup': row[metric],
                    'gap': gap,
                    'relative_gap': gap / overall if overall > 0 else np.nan,
                    'n': row['n'],
                    'significant': abs(gap) > threshold
                })
    
    return pd.DataFrame(gaps).sort_values('gap', key=abs, ascending=False)
