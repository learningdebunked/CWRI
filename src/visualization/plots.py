"""
Visualization utilities for CVD risk prediction analysis.
Creates publication-quality figures for model evaluation and results.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check for matplotlib
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logger.warning("Matplotlib not installed. Visualization will be limited.")

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False


class CVDVisualizer:
    """Visualization tools for CVD risk prediction analysis."""
    
    def __init__(self, style: str = 'seaborn-v0_8-whitegrid', figsize: Tuple[int, int] = (10, 6)):
        """
        Initialize visualizer.
        
        Args:
            style: Matplotlib style
            figsize: Default figure size
        """
        self.figsize = figsize
        
        if MATPLOTLIB_AVAILABLE:
            try:
                plt.style.use(style)
            except:
                plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn' in plt.style.available else 'default')
        
        if SEABORN_AVAILABLE:
            sns.set_palette("husl")
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        model_name: str = "Model",
        ax: Optional[Any] = None,
        show_ci: bool = True
    ) -> Optional[Any]:
        """
        Plot ROC curve with optional confidence interval.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            model_name: Model name for legend
            ax: Optional matplotlib axis
            show_ci: Whether to show bootstrap CI
        
        Returns:
            Matplotlib axis
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("Matplotlib not available")
            return None
        
        from sklearn.metrics import roc_curve, roc_auc_score
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        
        ax.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
        
        if show_ci:
            # Bootstrap CI
            n_bootstrap = 100
            tpr_bootstrap = []
            
            mean_fpr = np.linspace(0, 1, 100)
            
            for _ in range(n_bootstrap):
                idx = np.random.choice(len(y_true), len(y_true), replace=True)
                fpr_b, tpr_b, _ = roc_curve(y_true[idx], y_proba[idx])
                tpr_interp = np.interp(mean_fpr, fpr_b, tpr_b)
                tpr_bootstrap.append(tpr_interp)
            
            tpr_bootstrap = np.array(tpr_bootstrap)
            tpr_lower = np.percentile(tpr_bootstrap, 2.5, axis=0)
            tpr_upper = np.percentile(tpr_bootstrap, 97.5, axis=0)
            
            ax.fill_between(mean_fpr, tpr_lower, tpr_upper, alpha=0.2)
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve', fontsize=14)
        ax.legend(loc='lower right')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        return ax
    
    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        model_name: str = "Model",
        ax: Optional[Any] = None
    ) -> Optional[Any]:
        """
        Plot Precision-Recall curve.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            model_name: Model name for legend
            ax: Optional matplotlib axis
        
        Returns:
            Matplotlib axis
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        from sklearn.metrics import precision_recall_curve, average_precision_score
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        ap = average_precision_score(y_true, y_proba)
        
        ax.plot(recall, precision, lw=2, label=f'{model_name} (AP = {ap:.3f})')
        
        # Baseline (prevalence)
        prevalence = y_true.mean()
        ax.axhline(y=prevalence, color='k', linestyle='--', lw=1, label=f'Baseline ({prevalence:.3f})')
        
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curve', fontsize=14)
        ax.legend(loc='upper right')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        return ax
    
    def plot_calibration_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bins: int = 10,
        model_name: str = "Model",
        ax: Optional[Any] = None
    ) -> Optional[Any]:
        """
        Plot calibration curve.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            n_bins: Number of calibration bins
            model_name: Model name
            ax: Optional matplotlib axis
        
        Returns:
            Matplotlib axis
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        from sklearn.calibration import calibration_curve
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        
        prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins)
        
        ax.plot(prob_pred, prob_true, 's-', lw=2, label=model_name)
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfectly calibrated')
        
        ax.set_xlabel('Mean Predicted Probability', fontsize=12)
        ax.set_ylabel('Observed Frequency', fontsize=12)
        ax.set_title('Calibration Curve', fontsize=14)
        ax.legend(loc='upper left')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        return ax
    
    def plot_decision_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        model_name: str = "Model",
        ax: Optional[Any] = None
    ) -> Optional[Any]:
        """
        Plot decision curve analysis.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            model_name: Model name
            ax: Optional matplotlib axis
        
        Returns:
            Matplotlib axis
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        
        thresholds = np.linspace(0.01, 0.99, 99)
        n = len(y_true)
        prevalence = y_true.mean()
        
        nb_model = []
        nb_all = []
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            tp = ((y_pred == 1) & (y_true == 1)).sum()
            fp = ((y_pred == 1) & (y_true == 0)).sum()
            
            odds = threshold / (1 - threshold)
            
            nb_model.append((tp / n) - (fp / n) * odds)
            nb_all.append(prevalence - (1 - prevalence) * odds)
        
        ax.plot(thresholds, nb_model, lw=2, label=model_name)
        ax.plot(thresholds, nb_all, 'g--', lw=1, label='Treat All')
        ax.axhline(y=0, color='k', linestyle='--', lw=1, label='Treat None')
        
        ax.set_xlabel('Threshold Probability', fontsize=12)
        ax.set_ylabel('Net Benefit', fontsize=12)
        ax.set_title('Decision Curve Analysis', fontsize=14)
        ax.legend(loc='upper right')
        ax.set_xlim([0, 1])
        ax.set_ylim([-0.1, max(nb_model) + 0.05])
        
        return ax
    
    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_n: int = 20,
        ax: Optional[Any] = None
    ) -> Optional[Any]:
        """
        Plot feature importance.
        
        Args:
            importance_df: DataFrame with 'feature' and 'importance' columns
            top_n: Number of top features to show
            ax: Optional matplotlib axis
        
        Returns:
            Matplotlib axis
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 8))
        
        df = importance_df.nlargest(top_n, 'importance')
        
        if SEABORN_AVAILABLE:
            sns.barplot(data=df, x='importance', y='feature', ax=ax)
        else:
            ax.barh(df['feature'], df['importance'])
        
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_ylabel('Feature', fontsize=12)
        ax.set_title(f'Top {top_n} Feature Importance', fontsize=14)
        
        return ax
    
    def plot_risk_distribution(
        self,
        y_proba: np.ndarray,
        y_true: Optional[np.ndarray] = None,
        ax: Optional[Any] = None
    ) -> Optional[Any]:
        """
        Plot predicted risk distribution.
        
        Args:
            y_proba: Predicted probabilities
            y_true: Optional true labels for stratification
            ax: Optional matplotlib axis
        
        Returns:
            Matplotlib axis
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        
        if y_true is not None:
            if SEABORN_AVAILABLE:
                sns.histplot(y_proba[y_true == 0], bins=30, alpha=0.5, label='No CVD', ax=ax)
                sns.histplot(y_proba[y_true == 1], bins=30, alpha=0.5, label='CVD', ax=ax)
            else:
                ax.hist(y_proba[y_true == 0], bins=30, alpha=0.5, label='No CVD')
                ax.hist(y_proba[y_true == 1], bins=30, alpha=0.5, label='CVD')
            ax.legend()
        else:
            if SEABORN_AVAILABLE:
                sns.histplot(y_proba, bins=30, ax=ax)
            else:
                ax.hist(y_proba, bins=30)
        
        ax.set_xlabel('Predicted Risk', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Predicted Risk Distribution', fontsize=14)
        
        return ax
    
    def plot_intervention_effects(
        self,
        intervention_results: pd.DataFrame,
        ax: Optional[Any] = None
    ) -> Optional[Any]:
        """
        Plot intervention effects comparison.
        
        Args:
            intervention_results: DataFrame with intervention results
            ax: Optional matplotlib axis
        
        Returns:
            Matplotlib axis
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 8))
        
        df = intervention_results.sort_values('absolute_risk_reduction', ascending=True)
        
        colors = ['green' if x > 0 else 'red' for x in df['absolute_risk_reduction']]
        
        ax.barh(df['intervention'], df['absolute_risk_reduction'], color=colors)
        ax.axvline(x=0, color='k', linestyle='-', lw=0.5)
        
        ax.set_xlabel('Absolute Risk Reduction', fontsize=12)
        ax.set_ylabel('Intervention', fontsize=12)
        ax.set_title('Effect of Behavioral Interventions on CVD Risk', fontsize=14)
        
        return ax
    
    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        metric: str = 'auc_roc',
        ax: Optional[Any] = None
    ) -> Optional[Any]:
        """
        Plot model comparison.
        
        Args:
            comparison_df: DataFrame with model comparison results
            metric: Metric to compare
            ax: Optional matplotlib axis
        
        Returns:
            Matplotlib axis
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        
        models = comparison_df.index.tolist()
        values = comparison_df[metric].values
        
        if SEABORN_AVAILABLE:
            sns.barplot(x=models, y=values, ax=ax)
        else:
            ax.bar(models, values)
        
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel(metric.upper().replace('_', ' '), fontsize=12)
        ax.set_title(f'Model Comparison: {metric.upper()}', fontsize=14)
        ax.tick_params(axis='x', rotation=45)
        
        return ax
    
    def plot_subgroup_performance(
        self,
        subgroup_df: pd.DataFrame,
        subgroup_col: str,
        metric: str = 'auc_roc',
        ax: Optional[Any] = None
    ) -> Optional[Any]:
        """
        Plot performance across subgroups.
        
        Args:
            subgroup_df: DataFrame with subgroup results
            subgroup_col: Column name for subgroups
            metric: Metric to plot
            ax: Optional matplotlib axis
        
        Returns:
            Matplotlib axis
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        
        if SEABORN_AVAILABLE:
            sns.barplot(data=subgroup_df, x=subgroup_col, y=metric, ax=ax)
        else:
            ax.bar(subgroup_df[subgroup_col], subgroup_df[metric])
        
        ax.set_xlabel(subgroup_col.replace('_', ' ').title(), fontsize=12)
        ax.set_ylabel(metric.upper().replace('_', ' '), fontsize=12)
        ax.set_title(f'Performance by {subgroup_col.replace("_", " ").title()}', fontsize=14)
        ax.tick_params(axis='x', rotation=45)
        
        return ax
    
    def create_summary_figure(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        model_name: str = "Model",
        save_path: Optional[str] = None
    ) -> Optional[Any]:
        """
        Create comprehensive summary figure with multiple plots.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            model_name: Model name
            save_path: Optional path to save figure
        
        Returns:
            Matplotlib figure
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # ROC curve
        self.plot_roc_curve(y_true, y_proba, model_name, ax=axes[0, 0])
        
        # Precision-Recall curve
        self.plot_precision_recall_curve(y_true, y_proba, model_name, ax=axes[0, 1])
        
        # Calibration curve
        self.plot_calibration_curve(y_true, y_proba, model_name=model_name, ax=axes[1, 0])
        
        # Risk distribution
        self.plot_risk_distribution(y_proba, y_true, ax=axes[1, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Figure saved to {save_path}")
        
        return fig
    
    def plot_privacy_utility_tradeoff(
        self,
        epsilon_values: List[float],
        auc_values: List[float],
        ax: Optional[Any] = None
    ) -> Optional[Any]:
        """
        Plot privacy-utility tradeoff for differential privacy.
        
        Args:
            epsilon_values: Privacy budget values
            auc_values: Corresponding AUC values
            ax: Optional matplotlib axis
        
        Returns:
            Matplotlib axis
        """
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(epsilon_values, auc_values, 'o-', lw=2, markersize=8)
        
        ax.set_xlabel('Privacy Budget (ε)', fontsize=12)
        ax.set_ylabel('AUC-ROC', fontsize=12)
        ax.set_title('Privacy-Utility Tradeoff', fontsize=14)
        ax.set_xscale('log')
        
        return ax


def plot_calibration_curve(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    n_bins: int = 10,
    strategy: str = 'uniform',
    ax=None,
    figsize: Tuple[int, int] = (8, 8)
):
    """
    Plot calibration curves for multiple models.
    
    Args:
        y_true: True binary outcomes
        predictions: Dictionary of model_name -> predicted probabilities
        n_bins: Number of bins
        strategy: 'uniform' or 'quantile'
        ax: Optional matplotlib axis
        figsize: Figure size
        
    Returns:
        Matplotlib axis
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("Matplotlib not available")
        return None
    
    from src.evaluation.calibration import CalibrationMetrics
    
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    
    metrics = CalibrationMetrics(n_bins=n_bins)
    colors = plt.cm.tab10(np.linspace(0, 1, len(predictions)))
    
    for (model_name, y_prob), color in zip(predictions.items(), colors):
        curve_data = metrics.get_calibration_curve_data(y_true, y_prob, n_bins, strategy)
        
        ax.plot(
            curve_data['mean_predicted'],
            curve_data['observed_frequency'],
            'o-',
            label=model_name,
            color=color,
            markersize=8,
            linewidth=2
        )
        
        # Confidence intervals
        ax.fill_between(
            curve_data['mean_predicted'],
            curve_data['ci_lower'],
            curve_data['ci_upper'],
            alpha=0.2,
            color=color
        )
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=1.5)
    
    ax.set_xlabel('Mean Predicted Probability', fontsize=12)
    ax.set_ylabel('Observed Frequency', fontsize=12)
    ax.set_title('Calibration Plot', fontsize=14)
    ax.legend(loc='lower right')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_decision_curve(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    threshold_range: Tuple[float, float] = (0.01, 0.50),
    ax=None,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot decision curves for clinical utility assessment.
    
    Args:
        y_true: True binary outcomes
        predictions: Dictionary of model_name -> predicted probabilities
        threshold_range: Range of thresholds to plot
        ax: Optional matplotlib axis
        figsize: Figure size
        
    Returns:
        Matplotlib axis
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("Matplotlib not available")
        return None
    
    from src.evaluation.decision_curve import DecisionCurveAnalysis
    
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    
    dca = DecisionCurveAnalysis(threshold_range=threshold_range, n_thresholds=100)
    results = dca.run_dca(y_true, predictions, include_treat_all=True)
    
    # Filter to threshold range
    mask = (results['threshold'] >= threshold_range[0]) & (results['threshold'] <= threshold_range[1])
    results = results[mask]
    
    # Plot treat none
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1, label='Treat None')
    
    # Plot treat all
    ax.plot(
        results['threshold'],
        results['Treat All'],
        'k--',
        linewidth=1.5,
        label='Treat All'
    )
    
    # Plot each model
    colors = plt.cm.tab10(np.linspace(0, 1, len(predictions)))
    for (model_name, _), color in zip(predictions.items(), colors):
        ax.plot(
            results['threshold'],
            results[model_name],
            linewidth=2,
            label=model_name,
            color=color
        )
    
    ax.set_xlabel('Threshold Probability', fontsize=12)
    ax.set_ylabel('Net Benefit', fontsize=12)
    ax.set_title('Decision Curve Analysis', fontsize=14)
    ax.legend(loc='upper right')
    ax.set_xlim(threshold_range)
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_roc_comparison(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    ax=None,
    figsize: Tuple[int, int] = (8, 8)
):
    """
    Plot ROC curves for multiple models with AUC values.
    
    Args:
        y_true: True binary outcomes
        predictions: Dictionary of model_name -> predicted probabilities
        ax: Optional matplotlib axis
        figsize: Figure size
        
    Returns:
        Matplotlib axis
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("Matplotlib not available")
        return None
    
    from sklearn.metrics import roc_curve, roc_auc_score
    
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(predictions)))
    
    for (model_name, y_prob), color in zip(predictions.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        
        ax.plot(
            fpr, tpr,
            linewidth=2,
            label=f'{model_name} (AUC = {auc:.3f})',
            color=color
        )
    
    # Diagonal reference line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve Comparison', fontsize=14)
    ax.legend(loc='lower right')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_precision_recall_comparison(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    ax=None,
    figsize: Tuple[int, int] = (8, 8)
):
    """
    Plot Precision-Recall curves for multiple models.
    
    Args:
        y_true: True binary outcomes
        predictions: Dictionary of model_name -> predicted probabilities
        ax: Optional matplotlib axis
        figsize: Figure size
        
    Returns:
        Matplotlib axis
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("Matplotlib not available")
        return None
    
    from sklearn.metrics import precision_recall_curve, average_precision_score
    
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(predictions)))
    
    for (model_name, y_prob), color in zip(predictions.items(), colors):
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        
        ax.plot(
            recall, precision,
            linewidth=2,
            label=f'{model_name} (AP = {ap:.3f})',
            color=color
        )
    
    # Baseline (prevalence)
    prevalence = y_true.mean()
    ax.axhline(y=prevalence, color='k', linestyle='--', linewidth=1, label=f'Baseline ({prevalence:.2f})')
    
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve Comparison', fontsize=14)
    ax.legend(loc='upper right')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_subgroup_performance(
    results_df: pd.DataFrame,
    metric: str = 'auc_roc',
    ax=None,
    figsize: Tuple[int, int] = (12, 6)
):
    """
    Plot model performance across subgroups.
    
    Args:
        results_df: DataFrame with subgroup, model, and metric columns
        metric: Metric to plot
        ax: Optional matplotlib axis
        figsize: Figure size
        
    Returns:
        Matplotlib axis
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("Matplotlib not available")
        return None
    
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    
    if SEABORN_AVAILABLE:
        sns.barplot(data=results_df, x='subgroup', y=metric, hue='model', ax=ax)
    else:
        # Simple grouped bar chart
        subgroups = results_df['subgroup'].unique()
        models = results_df['model'].unique()
        x = np.arange(len(subgroups))
        width = 0.8 / len(models)
        
        for i, model in enumerate(models):
            model_data = results_df[results_df['model'] == model]
            values = [model_data[model_data['subgroup'] == sg][metric].values[0] 
                     for sg in subgroups]
            ax.bar(x + i * width, values, width, label=model)
        
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(subgroups, rotation=45, ha='right')
        ax.legend()
    
    ax.set_xlabel('Subgroup', fontsize=12)
    ax.set_ylabel(metric.upper().replace('_', ' '), fontsize=12)
    ax.set_title(f'Model Performance by Subgroup', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    return ax


def create_comprehensive_evaluation_figure(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    figsize: Tuple[int, int] = (16, 12),
    save_path: str = None
):
    """
    Create comprehensive evaluation figure with multiple panels.
    
    Args:
        y_true: True binary outcomes
        predictions: Dictionary of model_name -> predicted probabilities
        figsize: Figure size
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("Matplotlib not available")
        return None
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # ROC curves
    plot_roc_comparison(y_true, predictions, ax=axes[0, 0])
    
    # Calibration curves
    plot_calibration_curve(y_true, predictions, ax=axes[0, 1])
    
    # Decision curves
    plot_decision_curve(y_true, predictions, ax=axes[1, 0])
    
    # Precision-Recall curves
    plot_precision_recall_comparison(y_true, predictions, ax=axes[1, 1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Figure saved to {save_path}")
    
    return fig


if __name__ == "__main__":
    # Test visualization
    np.random.seed(42)
    
    n = 1000
    y_true = np.random.binomial(1, 0.2, n)
    y_proba = np.random.beta(2, 5, n)
    y_proba[y_true == 1] = np.random.beta(5, 2, y_true.sum())
    
    print("=== Visualization Test ===")
    viz = CVDVisualizer()
    
    if MATPLOTLIB_AVAILABLE:
        # Create summary figure
        fig = viz.create_summary_figure(y_true, y_proba, "Test Model")
        plt.show()
        
        print("Visualization test completed successfully")
    else:
        print("Matplotlib not available - skipping visualization test")
