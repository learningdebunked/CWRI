"""
SHAP (SHapley Additive exPlanations) Integration Module.

Provides comprehensive SHAP-based model interpretability including:
- SHAP value computation for various model types
- Summary plots, dependence plots, force plots
- Feature importance ranking
- Interaction effects analysis
- Local and global explanations
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import logging
import warnings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _get_shap():
    """Lazy-load SHAP to avoid import-time failures from optional deps."""
    try:
        import shap
        return shap
    except Exception as e:
        logger.warning("SHAP unavailable (%s). Install with: pip install shap", e)
        return None


def _get_matplotlib():
    """Lazy-load matplotlib only when plotting is requested."""
    try:
        import matplotlib.pyplot as plt
        return plt
    except Exception as e:
        logger.warning("matplotlib unavailable (%s). Install with: pip install matplotlib", e)
        return None


class SHAPExplainer:
    """
    Comprehensive SHAP-based model explainer for CVD risk prediction.
    
    Supports:
    - Tree-based models (XGBoost, LightGBM, Random Forest)
    - Linear models
    - Deep learning models (via DeepExplainer or GradientExplainer)
    - Any model via KernelExplainer (slower)
    """
    
    def __init__(
        self,
        model: Any,
        model_type: str = 'auto',
        feature_names: List[str] = None,
        background_samples: int = 100
    ):
        """
        Initialize SHAP explainer.
        
        Args:
            model: Trained model to explain
            model_type: Type of model ('tree', 'linear', 'deep', 'kernel', 'auto')
            feature_names: List of feature names
            background_samples: Number of background samples for KernelExplainer
        """
        self._shap = _get_shap()
        if self._shap is None:
            raise ImportError("SHAP is required. Install with: pip install shap")
        
        self.model = model
        self.model_type = model_type
        self.feature_names = feature_names
        self.background_samples = background_samples
        
        self.explainer = None
        self.shap_values = None
        self.expected_value = None
        self.X_explained = None
        self._plt = None
    
    def _detect_model_type(self, model: Any) -> str:
        """Auto-detect model type for appropriate explainer."""
        model_class = type(model).__name__.lower()
        
        # Tree-based models
        tree_keywords = ['xgb', 'lgb', 'lightgbm', 'catboost', 'randomforest', 
                        'gradientboosting', 'extratrees', 'decisiontree']
        if any(kw in model_class for kw in tree_keywords):
            return 'tree'
        
        # Linear models
        linear_keywords = ['linear', 'logistic', 'ridge', 'lasso', 'elasticnet']
        if any(kw in model_class for kw in linear_keywords):
            return 'linear'
        
        # Deep learning
        deep_keywords = ['neural', 'mlp', 'deep', 'keras', 'torch', 'nn']
        if any(kw in model_class for kw in deep_keywords):
            return 'deep'
        
        # Default to kernel (works for any model)
        return 'kernel'
    
    def fit(
        self,
        X_background: np.ndarray,
        X_explain: np.ndarray = None
    ) -> 'SHAPExplainer':
        """
        Fit the SHAP explainer and compute SHAP values.
        
        Args:
            X_background: Background data for explainer
            X_explain: Data to explain (if None, uses X_background)
            
        Returns:
            Self for chaining
        """
        if self.model_type == 'auto':
            self.model_type = self._detect_model_type(self.model)
        
        logger.info(f"Creating {self.model_type} SHAP explainer")
        
        # Create appropriate explainer
        if self.model_type == 'tree':
            self.explainer = self._shap.TreeExplainer(self.model)
        
        elif self.model_type == 'linear':
            self.explainer = self._shap.LinearExplainer(
                self.model, 
                X_background,
                feature_perturbation="interventional"
            )
        
        elif self.model_type == 'deep':
            try:
                self.explainer = self._shap.DeepExplainer(self.model, X_background)
            except:
                logger.warning("DeepExplainer failed, falling back to KernelExplainer")
                self.model_type = 'kernel'
                self._create_kernel_explainer(X_background)
        
        elif self.model_type == 'kernel':
            self._create_kernel_explainer(X_background)
        
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")
        
        # Compute SHAP values
        if X_explain is None:
            X_explain = X_background
        
        self.X_explained = X_explain
        self._compute_shap_values(X_explain)
        
        return self
    
    def _create_kernel_explainer(self, X_background: np.ndarray):
        """Create KernelExplainer with background sampling."""
        # Sample background data if too large
        if len(X_background) > self.background_samples:
            idx = np.random.choice(
                len(X_background), 
                self.background_samples, 
                replace=False
            )
            X_background = X_background[idx]
        
        # Get prediction function
        if hasattr(self.model, 'predict_proba'):
            predict_fn = lambda x: self.model.predict_proba(x)[:, 1]
        else:
            predict_fn = self.model.predict
        
        self.explainer = self._shap.KernelExplainer(predict_fn, X_background)
    
    def _compute_shap_values(self, X: np.ndarray):
        """Compute SHAP values for given data."""
        logger.info(f"Computing SHAP values for {len(X)} samples")
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            if self.model_type == 'kernel':
                self.shap_values = self.explainer.shap_values(X, nsamples=100)
            else:
                self.shap_values = self.explainer.shap_values(X)
        
        # Handle multi-output (binary classification)
        if isinstance(self.shap_values, list):
            # Use positive class SHAP values
            self.shap_values = self.shap_values[1] if len(self.shap_values) > 1 else self.shap_values[0]
        
        # Get expected value
        if hasattr(self.explainer, 'expected_value'):
            self.expected_value = self.explainer.expected_value
            if isinstance(self.expected_value, (list, np.ndarray)):
                self.expected_value = self.expected_value[1] if len(self.expected_value) > 1 else self.expected_value[0]
        
        logger.info("SHAP values computed successfully")
    
    def get_feature_importance(
        self,
        importance_type: str = 'mean_abs'
    ) -> pd.DataFrame:
        """
        Get global feature importance from SHAP values.
        
        Args:
            importance_type: 'mean_abs' for mean absolute SHAP,
                           'mean' for mean SHAP (directional)
                           
        Returns:
            DataFrame with feature importances
        """
        if self.shap_values is None:
            raise ValueError("Must call fit() first")
        
        if importance_type == 'mean_abs':
            importance = np.abs(self.shap_values).mean(axis=0)
        elif importance_type == 'mean':
            importance = self.shap_values.mean(axis=0)
        else:
            raise ValueError(f"Unknown importance_type: {importance_type}")
        
        feature_names = self.feature_names or [f'feature_{i}' for i in range(len(importance))]
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance,
            'importance_abs': np.abs(importance)
        }).sort_values('importance_abs', ascending=False)
        
        df['rank'] = range(1, len(df) + 1)
        df['cumulative_importance'] = df['importance_abs'].cumsum() / df['importance_abs'].sum()
        
        return df
    
    def get_local_explanation(
        self,
        idx: int
    ) -> Dict[str, Any]:
        """
        Get local explanation for a single prediction.
        
        Args:
            idx: Index of sample to explain
            
        Returns:
            Dictionary with local explanation details
        """
        if self.shap_values is None:
            raise ValueError("Must call fit() first")
        
        shap_vals = self.shap_values[idx]
        feature_names = self.feature_names or [f'feature_{i}' for i in range(len(shap_vals))]
        
        # Sort by absolute SHAP value
        sorted_idx = np.argsort(np.abs(shap_vals))[::-1]
        
        contributions = []
        for i in sorted_idx:
            contributions.append({
                'feature': feature_names[i],
                'value': self.X_explained[idx, i] if self.X_explained is not None else None,
                'shap_value': shap_vals[i],
                'direction': 'increases risk' if shap_vals[i] > 0 else 'decreases risk'
            })
        
        return {
            'sample_idx': idx,
            'base_value': self.expected_value,
            'prediction': self.expected_value + shap_vals.sum() if self.expected_value else shap_vals.sum(),
            'contributions': contributions,
            'top_positive': [c for c in contributions if c['shap_value'] > 0][:5],
            'top_negative': [c for c in contributions if c['shap_value'] < 0][:5]
        }
    
    def get_interaction_values(
        self,
        X: np.ndarray = None,
        max_samples: int = 500
    ) -> np.ndarray:
        """
        Compute SHAP interaction values.
        
        Args:
            X: Data to compute interactions for
            max_samples: Maximum samples (interactions are expensive)
            
        Returns:
            Interaction values array (n_samples, n_features, n_features)
        """
        if self.model_type != 'tree':
            logger.warning("Interaction values only supported for tree models")
            return None
        
        if X is None:
            X = self.X_explained
        
        if len(X) > max_samples:
            idx = np.random.choice(len(X), max_samples, replace=False)
            X = X[idx]
        
        logger.info(f"Computing interaction values for {len(X)} samples")
        interaction_values = self.explainer.shap_interaction_values(X)
        
        if isinstance(interaction_values, list):
            interaction_values = interaction_values[1]
        
        return interaction_values
    
    def plot_summary(
        self,
        plot_type: str = 'dot',
        max_display: int = 20,
        save_path: str = None
    ):
        """
        Create SHAP summary plot.
        
        Args:
            plot_type: 'dot', 'bar', or 'violin'
            max_display: Maximum features to display
            save_path: Path to save figure
        """
        if self._plt is None:
            self._plt = _get_matplotlib()
        if self._plt is None:
            logger.warning("Matplotlib not available")
            return
        
        if self.shap_values is None:
            raise ValueError("Must call fit() first")
        
        plt = self._plt
        shap = self._shap
        
        plt.figure(figsize=(10, 8))
        
        shap.summary_plot(
            self.shap_values,
            self.X_explained,
            feature_names=self.feature_names,
            plot_type=plot_type,
            max_display=max_display,
            show=False
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Summary plot saved to {save_path}")
        
        return plt.gcf()
    
    def plot_bar(
        self,
        max_display: int = 20,
        save_path: str = None
    ):
        """Create SHAP bar plot of feature importance."""
        if self._plt is None:
            self._plt = _get_matplotlib()
        if self._plt is None:
            return
        
        plt = self._plt
        shap = self._shap
        
        plt.figure(figsize=(10, 8))
        
        shap.summary_plot(
            self.shap_values,
            self.X_explained,
            feature_names=self.feature_names,
            plot_type='bar',
            max_display=max_display,
            show=False
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf()
    
    def plot_dependence(
        self,
        feature: Union[str, int],
        interaction_feature: Union[str, int] = 'auto',
        save_path: str = None
    ):
        """
        Create SHAP dependence plot.
        
        Args:
            feature: Feature to plot
            interaction_feature: Feature for coloring ('auto' for automatic)
            save_path: Path to save figure
        """
        if self._plt is None:
            self._plt = _get_matplotlib()
        if self._plt is None:
            return
        
        plt = self._plt
        shap = self._shap
        
        plt.figure(figsize=(10, 6))
        
        shap.dependence_plot(
            feature,
            self.shap_values,
            self.X_explained,
            feature_names=self.feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf()
    
    def plot_force(
        self,
        idx: int,
        save_path: str = None
    ):
        """
        Create SHAP force plot for single prediction.
        
        Args:
            idx: Sample index
            save_path: Path to save figure
        """
        if self._plt is None:
            self._plt = _get_matplotlib()
        if self._plt is None:
            return
        
        plt = self._plt
        shap = self._shap
        
        shap.force_plot(
            self.expected_value,
            self.shap_values[idx],
            self.X_explained[idx] if self.X_explained is not None else None,
            feature_names=self.feature_names,
            matplotlib=True,
            show=False
        )
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf()
    
    def plot_waterfall(
        self,
        idx: int,
        max_display: int = 15,
        save_path: str = None
    ):
        """
        Create SHAP waterfall plot for single prediction.
        
        Args:
            idx: Sample index
            max_display: Maximum features to display
            save_path: Path to save figure
        """
        if self._plt is None:
            self._plt = _get_matplotlib()
        if self._plt is None:
            return
        
        plt = self._plt
        shap = self._shap
        
        plt.figure(figsize=(10, 8))
        
        explanation = shap.Explanation(
            values=self.shap_values[idx],
            base_values=self.expected_value,
            data=self.X_explained[idx] if self.X_explained is not None else None,
            feature_names=self.feature_names
        )
        
        shap.waterfall_plot(explanation, max_display=max_display, show=False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf()
    
    def plot_beeswarm(
        self,
        max_display: int = 20,
        save_path: str = None
    ):
        """Create SHAP beeswarm plot."""
        if self._plt is None:
            self._plt = _get_matplotlib()
        if self._plt is None:
            return
        
        plt = self._plt
        shap = self._shap
        
        plt.figure(figsize=(10, 8))
        
        explanation = shap.Explanation(
            values=self.shap_values,
            base_values=np.full(len(self.shap_values), self.expected_value),
            data=self.X_explained,
            feature_names=self.feature_names
        )
        
        shap.plots.beeswarm(explanation, max_display=max_display, show=False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf()
    
    def generate_report(
        self,
        output_dir: str = None,
        top_n: int = 10
    ) -> Dict[str, Any]:
        """
        Generate comprehensive SHAP analysis report.
        
        Args:
            output_dir: Directory to save plots
            top_n: Number of top features to include
            
        Returns:
            Dictionary with report contents
        """
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        # Feature importance
        importance_df = self.get_feature_importance()
        
        # Top features
        top_features = importance_df.head(top_n)
        
        # Generate plots if output_dir specified
        if output_dir:
            if self._plt is None:
                self._plt = _get_matplotlib()
            if self._plt is not None:
                plt = self._plt
                
                self.plot_summary(save_path=str(output_dir / 'shap_summary.png'))
                plt.close()
                
                self.plot_bar(save_path=str(output_dir / 'shap_bar.png'))
                plt.close()
                
                # Dependence plots for top 5 features
                for i, row in top_features.head(5).iterrows():
                    feature = row['feature']
                    self.plot_dependence(
                        feature, 
                        save_path=str(output_dir / f'shap_dependence_{feature}.png')
                    )
                    plt.close()
        
        report = {
            'n_samples_explained': len(self.shap_values),
            'n_features': self.shap_values.shape[1],
            'expected_value': self.expected_value,
            'feature_importance': importance_df.to_dict('records'),
            'top_features': top_features.to_dict('records'),
            'mean_abs_shap': np.abs(self.shap_values).mean(),
            'shap_range': (self.shap_values.min(), self.shap_values.max())
        }
        
        return report


def explain_model(
    model: Any,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str] = None,
    model_type: str = 'auto'
) -> Tuple[SHAPExplainer, pd.DataFrame]:
    """
    Convenience function to explain a model with SHAP.
    
    Args:
        model: Trained model
        X_train: Training data (for background)
        X_test: Test data to explain
        feature_names: Feature names
        model_type: Model type for explainer
        
    Returns:
        Tuple of (SHAPExplainer, feature_importance_df)
    """
    explainer = SHAPExplainer(
        model=model,
        model_type=model_type,
        feature_names=feature_names
    )
    
    # Use sample of training data as background
    n_background = min(100, len(X_train))
    idx = np.random.choice(len(X_train), n_background, replace=False)
    X_background = X_train[idx]
    
    explainer.fit(X_background, X_test)
    importance_df = explainer.get_feature_importance()
    
    return explainer, importance_df
