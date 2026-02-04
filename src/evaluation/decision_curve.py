"""
Decision Curve Analysis (DCA) for Clinical Utility Assessment.

Implements decision curve analysis to evaluate the clinical utility of
CVD risk prediction models by comparing net benefit across threshold
probabilities.

Reference: Vickers AJ, Elkin EB. Decision curve analysis: a novel method
for evaluating prediction models. Med Decis Making. 2006;26(6):565-574.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DecisionCurveAnalysis:
    """
    Decision Curve Analysis for evaluating clinical utility of prediction models.
    
    DCA plots net benefit against threshold probability, allowing comparison
    of models with treat-all and treat-none strategies.
    """
    
    def __init__(
        self,
        thresholds: np.ndarray = None,
        threshold_range: Tuple[float, float] = (0.01, 0.99),
        n_thresholds: int = 100
    ):
        """
        Initialize DCA calculator.
        
        Args:
            thresholds: Specific threshold probabilities to evaluate
            threshold_range: Range of thresholds if not specified
            n_thresholds: Number of thresholds to evaluate
        """
        if thresholds is not None:
            self.thresholds = np.asarray(thresholds)
        else:
            self.thresholds = np.linspace(
                threshold_range[0], 
                threshold_range[1], 
                n_thresholds
            )
    
    def calculate_net_benefit(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        threshold: float
    ) -> float:
        """
        Calculate net benefit at a single threshold.
        
        Net Benefit = (TP/n) - (FP/n) * (pt / (1-pt))
        
        where pt is the threshold probability.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            threshold: Decision threshold
            
        Returns:
            Net benefit value
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        n = len(y_true)
        
        # Classify based on threshold
        y_pred = (y_prob >= threshold).astype(int)
        
        # Calculate confusion matrix elements
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        
        # Net benefit formula
        # Weight false positives by odds of threshold
        weight = threshold / (1 - threshold) if threshold < 1 else float('inf')
        
        net_benefit = (tp / n) - (fp / n) * weight
        
        return net_benefit
    
    def calculate_treat_all_benefit(
        self,
        y_true: np.ndarray,
        threshold: float
    ) -> float:
        """
        Calculate net benefit for treat-all strategy.
        
        Args:
            y_true: True binary outcomes
            threshold: Decision threshold
            
        Returns:
            Net benefit for treat-all
        """
        prevalence = np.mean(y_true)
        weight = threshold / (1 - threshold) if threshold < 1 else float('inf')
        
        return prevalence - (1 - prevalence) * weight
    
    def calculate_treat_none_benefit(self) -> float:
        """
        Calculate net benefit for treat-none strategy.
        
        Always returns 0 (no benefit, no harm).
        """
        return 0.0
    
    def run_dca(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        include_treat_all: bool = True
    ) -> pd.DataFrame:
        """
        Run decision curve analysis for multiple models.
        
        Args:
            y_true: True binary outcomes
            predictions: Dictionary of model_name -> predicted probabilities
            include_treat_all: Include treat-all strategy
            
        Returns:
            DataFrame with net benefits at each threshold
        """
        y_true = np.asarray(y_true)
        
        results = []
        
        for threshold in self.thresholds:
            row = {'threshold': threshold}
            
            # Treat none (always 0)
            row['Treat None'] = self.calculate_treat_none_benefit()
            
            # Treat all
            if include_treat_all:
                row['Treat All'] = self.calculate_treat_all_benefit(y_true, threshold)
            
            # Each model
            for model_name, y_prob in predictions.items():
                row[model_name] = self.calculate_net_benefit(y_true, y_prob, threshold)
            
            results.append(row)
        
        return pd.DataFrame(results)
    
    def calculate_net_benefit_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        model_name: str = "Model"
    ) -> pd.DataFrame:
        """
        Calculate net benefit curve for a single model.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            model_name: Name of the model
            
        Returns:
            DataFrame with threshold and net benefit columns
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        results = []
        
        for threshold in self.thresholds:
            nb = self.calculate_net_benefit(y_true, y_prob, threshold)
            nb_all = self.calculate_treat_all_benefit(y_true, threshold)
            
            results.append({
                'threshold': threshold,
                'net_benefit': nb,
                'treat_all': nb_all,
                'treat_none': 0.0
            })
        
        df = pd.DataFrame(results)
        df['model'] = model_name
        
        return df
    
    def calculate_clinical_utility_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        threshold_range: Tuple[float, float] = (0.05, 0.30)
    ) -> Dict[str, float]:
        """
        Calculate summary clinical utility metrics.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            threshold_range: Clinically relevant threshold range
            
        Returns:
            Dictionary with clinical utility metrics
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        # Filter thresholds to clinically relevant range
        relevant_thresholds = self.thresholds[
            (self.thresholds >= threshold_range[0]) & 
            (self.thresholds <= threshold_range[1])
        ]
        
        net_benefits = []
        treat_all_benefits = []
        
        for threshold in relevant_thresholds:
            nb = self.calculate_net_benefit(y_true, y_prob, threshold)
            nb_all = self.calculate_treat_all_benefit(y_true, threshold)
            net_benefits.append(nb)
            treat_all_benefits.append(nb_all)
        
        net_benefits = np.array(net_benefits)
        treat_all_benefits = np.array(treat_all_benefits)
        
        # Integrated net benefit (area under net benefit curve)
        integrated_nb = np.trapz(net_benefits, relevant_thresholds)
        
        # Net benefit improvement over treat-all
        nb_improvement = net_benefits - treat_all_benefits
        avg_improvement = np.mean(nb_improvement[nb_improvement > 0])
        
        # Threshold range where model is useful
        useful_mask = (net_benefits > 0) & (net_benefits > treat_all_benefits)
        useful_range = (
            relevant_thresholds[useful_mask].min() if useful_mask.any() else np.nan,
            relevant_thresholds[useful_mask].max() if useful_mask.any() else np.nan
        )
        
        return {
            'integrated_net_benefit': integrated_nb,
            'mean_net_benefit': np.mean(net_benefits),
            'max_net_benefit': np.max(net_benefits),
            'avg_improvement_over_treat_all': avg_improvement if not np.isnan(avg_improvement) else 0,
            'useful_threshold_range': useful_range,
            'pct_thresholds_useful': useful_mask.mean() * 100
        }
    
    def compare_models(
        self,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        threshold_range: Tuple[float, float] = (0.05, 0.30)
    ) -> pd.DataFrame:
        """
        Compare clinical utility of multiple models.
        
        Args:
            y_true: True binary outcomes
            predictions: Dictionary of model_name -> predicted probabilities
            threshold_range: Clinically relevant threshold range
            
        Returns:
            DataFrame comparing models
        """
        results = []
        
        for model_name, y_prob in predictions.items():
            metrics = self.calculate_clinical_utility_metrics(
                y_true, y_prob, threshold_range
            )
            metrics['model'] = model_name
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def calculate_nnt(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        threshold: float
    ) -> Dict[str, float]:
        """
        Calculate Number Needed to Treat (NNT) and related metrics.
        
        Args:
            y_true: True binary outcomes
            y_prob: Predicted probabilities
            threshold: Decision threshold
            
        Returns:
            Dictionary with NNT metrics
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)
        
        # Classify based on threshold
        y_pred = (y_prob >= threshold).astype(int)
        
        # Confusion matrix
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        
        # Positive predictive value
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        # Number needed to treat
        nnt = 1 / ppv if ppv > 0 else float('inf')
        
        # Number needed to screen
        n_positive = tp + fp
        nns = len(y_true) / n_positive if n_positive > 0 else float('inf')
        
        return {
            'threshold': threshold,
            'ppv': ppv,
            'nnt': nnt,
            'nns': nns,
            'n_treated': n_positive,
            'true_positives': tp,
            'false_positives': fp
        }


class NetReclassificationIndex:
    """
    Calculate Net Reclassification Index (NRI) and Integrated Discrimination Index (IDI).
    
    Compares two risk prediction models in terms of reclassification.
    """
    
    def __init__(self, risk_categories: List[float] = None):
        """
        Initialize NRI calculator.
        
        Args:
            risk_categories: Risk category boundaries (e.g., [0.05, 0.10, 0.20])
        """
        self.risk_categories = risk_categories or [0.05, 0.10, 0.20]
    
    def calculate_categorical_nri(
        self,
        y_true: np.ndarray,
        y_prob_old: np.ndarray,
        y_prob_new: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate categorical NRI using predefined risk categories.
        
        Args:
            y_true: True binary outcomes
            y_prob_old: Predictions from reference model
            y_prob_new: Predictions from new model
            
        Returns:
            Dictionary with NRI components
        """
        y_true = np.asarray(y_true)
        y_prob_old = np.asarray(y_prob_old)
        y_prob_new = np.asarray(y_prob_new)
        
        # Categorize predictions
        categories = [-np.inf] + self.risk_categories + [np.inf]
        cat_old = np.digitize(y_prob_old, categories)
        cat_new = np.digitize(y_prob_new, categories)
        
        # Events (cases)
        events = y_true == 1
        n_events = events.sum()
        
        # Non-events (controls)
        non_events = y_true == 0
        n_non_events = non_events.sum()
        
        # Reclassification among events
        events_up = np.sum((cat_new > cat_old) & events)
        events_down = np.sum((cat_new < cat_old) & events)
        nri_events = (events_up - events_down) / n_events if n_events > 0 else 0
        
        # Reclassification among non-events
        non_events_up = np.sum((cat_new > cat_old) & non_events)
        non_events_down = np.sum((cat_new < cat_old) & non_events)
        nri_non_events = (non_events_down - non_events_up) / n_non_events if n_non_events > 0 else 0
        
        # Total NRI
        nri = nri_events + nri_non_events
        
        return {
            'nri': nri,
            'nri_events': nri_events,
            'nri_non_events': nri_non_events,
            'events_reclassified_up': events_up,
            'events_reclassified_down': events_down,
            'non_events_reclassified_up': non_events_up,
            'non_events_reclassified_down': non_events_down,
            'n_events': n_events,
            'n_non_events': n_non_events
        }
    
    def calculate_continuous_nri(
        self,
        y_true: np.ndarray,
        y_prob_old: np.ndarray,
        y_prob_new: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate continuous (category-free) NRI.
        
        Args:
            y_true: True binary outcomes
            y_prob_old: Predictions from reference model
            y_prob_new: Predictions from new model
            
        Returns:
            Dictionary with continuous NRI
        """
        y_true = np.asarray(y_true)
        y_prob_old = np.asarray(y_prob_old)
        y_prob_new = np.asarray(y_prob_new)
        
        # Events
        events = y_true == 1
        n_events = events.sum()
        
        # Non-events
        non_events = y_true == 0
        n_non_events = non_events.sum()
        
        # NRI for events: proportion with increased risk
        if n_events > 0:
            events_up = np.sum(y_prob_new[events] > y_prob_old[events])
            events_down = np.sum(y_prob_new[events] < y_prob_old[events])
            nri_events = (events_up - events_down) / n_events
        else:
            nri_events = 0
        
        # NRI for non-events: proportion with decreased risk
        if n_non_events > 0:
            non_events_up = np.sum(y_prob_new[non_events] > y_prob_old[non_events])
            non_events_down = np.sum(y_prob_new[non_events] < y_prob_old[non_events])
            nri_non_events = (non_events_down - non_events_up) / n_non_events
        else:
            nri_non_events = 0
        
        nri = nri_events + nri_non_events
        
        return {
            'nri_continuous': nri,
            'nri_events': nri_events,
            'nri_non_events': nri_non_events
        }
    
    def calculate_idi(
        self,
        y_true: np.ndarray,
        y_prob_old: np.ndarray,
        y_prob_new: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate Integrated Discrimination Index (IDI).
        
        IDI = (mean_new_events - mean_old_events) - (mean_new_non_events - mean_old_non_events)
        
        Args:
            y_true: True binary outcomes
            y_prob_old: Predictions from reference model
            y_prob_new: Predictions from new model
            
        Returns:
            Dictionary with IDI components
        """
        y_true = np.asarray(y_true)
        y_prob_old = np.asarray(y_prob_old)
        y_prob_new = np.asarray(y_prob_new)
        
        events = y_true == 1
        non_events = y_true == 0
        
        # Mean predicted probabilities
        mean_old_events = y_prob_old[events].mean() if events.any() else 0
        mean_new_events = y_prob_new[events].mean() if events.any() else 0
        mean_old_non_events = y_prob_old[non_events].mean() if non_events.any() else 0
        mean_new_non_events = y_prob_new[non_events].mean() if non_events.any() else 0
        
        # Discrimination slopes
        is_old = mean_old_events - mean_old_non_events
        is_new = mean_new_events - mean_new_non_events
        
        # IDI
        idi = is_new - is_old
        
        # Relative IDI
        relative_idi = idi / is_old if is_old > 0 else float('inf')
        
        return {
            'idi': idi,
            'relative_idi': relative_idi,
            'is_old': is_old,
            'is_new': is_new,
            'mean_old_events': mean_old_events,
            'mean_new_events': mean_new_events,
            'mean_old_non_events': mean_old_non_events,
            'mean_new_non_events': mean_new_non_events
        }
    
    def comprehensive_comparison(
        self,
        y_true: np.ndarray,
        y_prob_old: np.ndarray,
        y_prob_new: np.ndarray,
        old_name: str = "Reference",
        new_name: str = "New Model"
    ) -> Dict[str, Any]:
        """
        Comprehensive comparison of two models.
        
        Args:
            y_true: True binary outcomes
            y_prob_old: Predictions from reference model
            y_prob_new: Predictions from new model
            old_name: Name of reference model
            new_name: Name of new model
            
        Returns:
            Dictionary with all comparison metrics
        """
        cat_nri = self.calculate_categorical_nri(y_true, y_prob_old, y_prob_new)
        cont_nri = self.calculate_continuous_nri(y_true, y_prob_old, y_prob_new)
        idi = self.calculate_idi(y_true, y_prob_old, y_prob_new)
        
        # AUC comparison
        from sklearn.metrics import roc_auc_score
        auc_old = roc_auc_score(y_true, y_prob_old)
        auc_new = roc_auc_score(y_true, y_prob_new)
        
        return {
            'models': {'reference': old_name, 'new': new_name},
            'auc_comparison': {
                'auc_reference': auc_old,
                'auc_new': auc_new,
                'auc_difference': auc_new - auc_old
            },
            'categorical_nri': cat_nri,
            'continuous_nri': cont_nri,
            'idi': idi,
            'summary': {
                'nri_categorical': cat_nri['nri'],
                'nri_continuous': cont_nri['nri_continuous'],
                'idi': idi['idi'],
                'auc_improvement': auc_new - auc_old,
                'new_model_better': (
                    cat_nri['nri'] > 0 and 
                    idi['idi'] > 0 and 
                    auc_new > auc_old
                )
            }
        }


def create_reclassification_table(
    y_true: np.ndarray,
    y_prob_old: np.ndarray,
    y_prob_new: np.ndarray,
    risk_categories: List[float] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create reclassification tables for events and non-events.
    
    Args:
        y_true: True binary outcomes
        y_prob_old: Predictions from reference model
        y_prob_new: Predictions from new model
        risk_categories: Risk category boundaries
        
    Returns:
        Tuple of (events_table, non_events_table)
    """
    if risk_categories is None:
        risk_categories = [0.05, 0.10, 0.20]
    
    categories = [-np.inf] + risk_categories + [np.inf]
    n_cats = len(categories) - 1
    
    cat_old = np.digitize(y_prob_old, categories)
    cat_new = np.digitize(y_prob_new, categories)
    
    # Create labels
    labels = []
    for i in range(n_cats):
        if i == 0:
            labels.append(f"<{risk_categories[0]*100:.0f}%")
        elif i == n_cats - 1:
            labels.append(f"≥{risk_categories[-1]*100:.0f}%")
        else:
            labels.append(f"{risk_categories[i-1]*100:.0f}-{risk_categories[i]*100:.0f}%")
    
    # Events table
    events = y_true == 1
    events_table = np.zeros((n_cats, n_cats), dtype=int)
    for i in range(n_cats):
        for j in range(n_cats):
            events_table[i, j] = np.sum((cat_old == i + 1) & (cat_new == j + 1) & events)
    
    events_df = pd.DataFrame(events_table, index=labels, columns=labels)
    events_df.index.name = 'Old Model'
    events_df.columns.name = 'New Model'
    
    # Non-events table
    non_events = y_true == 0
    non_events_table = np.zeros((n_cats, n_cats), dtype=int)
    for i in range(n_cats):
        for j in range(n_cats):
            non_events_table[i, j] = np.sum((cat_old == i + 1) & (cat_new == j + 1) & non_events)
    
    non_events_df = pd.DataFrame(non_events_table, index=labels, columns=labels)
    non_events_df.index.name = 'Old Model'
    non_events_df.columns.name = 'New Model'
    
    return events_df, non_events_df
