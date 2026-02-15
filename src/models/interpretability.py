"""
Model Interpretability and Causal Feature Attribution.
Implements SHAP, feature importance, and causal attribution methods.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging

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


class ModelInterpreter:
    """
    Comprehensive model interpretation for CVD risk prediction.
    Distinguishes between predictive importance and causal effects.
    """
    
    def __init__(self, model: Any, feature_names: List[str]):
        """
        Initialize interpreter.
        
        Args:
            model: Trained prediction model
            feature_names: List of feature names
        """
        self.model = model
        self.feature_names = feature_names
        self.shap_values = None
        self.explainer = None
        self._shap = None
    
    def compute_shap_values(
        self,
        X: np.ndarray,
        background_samples: int = 100
    ) -> np.ndarray:
        """
        Compute SHAP values for feature attribution.
        
        Args:
            X: Feature array to explain
            background_samples: Number of background samples for SHAP
        
        Returns:
            SHAP values array
        """
        if self._shap is None:
            self._shap = _get_shap()
        if self._shap is None:
            logger.warning("SHAP not available. Using permutation importance.")
            return self._permutation_importance(X)
        
        logger.info(f"Computing SHAP values for {len(X)} samples")
        
        # Select background data
        if len(X) > background_samples:
            background_idx = np.random.choice(len(X), background_samples, replace=False)
            background = X[background_idx]
        else:
            background = X
        
        # Create explainer based on model type
        model_type = type(self.model).__name__
        
        if hasattr(self.model, 'predict_proba'):
            # Tree-based or sklearn model
            try:
                self.explainer = self._shap.TreeExplainer(self.model)
                self.shap_values = self.explainer.shap_values(X)
                
                # For binary classification, take positive class
                if isinstance(self.shap_values, list):
                    self.shap_values = self.shap_values[1]
            except:
                # Fallback to KernelExplainer
                self.explainer = self._shap.KernelExplainer(
                    lambda x: self.model.predict_proba(x)[:, 1],
                    background
                )
                self.shap_values = self.explainer.shap_values(X)
        else:
            # Generic model
            self.explainer = self._shap.KernelExplainer(
                self.model.predict,
                background
            )
            self.shap_values = self.explainer.shap_values(X)
        
        logger.info(f"SHAP values computed. Shape: {self.shap_values.shape}")
        return self.shap_values
    
    def _permutation_importance(self, X: np.ndarray, n_repeats: int = 10) -> np.ndarray:
        """Fallback permutation importance when SHAP unavailable."""
        from sklearn.inspection import permutation_importance
        
        # Create dummy y for permutation importance
        y_pred = self.model.predict(X)
        
        result = permutation_importance(
            self.model, X, y_pred,
            n_repeats=n_repeats,
            random_state=42
        )
        
        # Convert to SHAP-like format (approximate)
        importance = result.importances_mean
        shap_approx = np.zeros_like(X)
        
        for i, imp in enumerate(importance):
            shap_approx[:, i] = (X[:, i] - X[:, i].mean()) * imp
        
        return shap_approx
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get global feature importance from SHAP values.
        
        Returns:
            DataFrame with feature importance
        """
        if self.shap_values is None:
            raise ValueError("Must compute SHAP values first")
        
        # Mean absolute SHAP value
        importance = np.abs(self.shap_values).mean(axis=0)
        
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance,
            'mean_shap': self.shap_values.mean(axis=0),
            'std_shap': self.shap_values.std(axis=0)
        }).sort_values('importance', ascending=False)
        
        return df
    
    def get_individual_explanation(
        self,
        X: np.ndarray,
        idx: int
    ) -> pd.DataFrame:
        """
        Get explanation for a single prediction.
        
        Args:
            X: Feature array
            idx: Index of sample to explain
        
        Returns:
            DataFrame with feature contributions
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        contributions = self.shap_values[idx]
        feature_values = X[idx]
        
        df = pd.DataFrame({
            'feature': self.feature_names,
            'value': feature_values,
            'shap_value': contributions,
            'abs_contribution': np.abs(contributions)
        }).sort_values('abs_contribution', ascending=False)
        
        return df
    
    def get_interaction_effects(
        self,
        X: np.ndarray,
        max_interactions: int = 10
    ) -> pd.DataFrame:
        """
        Compute SHAP interaction values.
        
        Args:
            X: Feature array
            max_interactions: Maximum number of interactions to return
        
        Returns:
            DataFrame with interaction effects
        """
        if self._shap is None:
            self._shap = _get_shap()
        if self._shap is None:
            logger.warning("SHAP not available for interaction effects")
            return pd.DataFrame()
        
        if self.explainer is None:
            self.compute_shap_values(X)
        
        try:
            # Only works with TreeExplainer
            interaction_values = self.explainer.shap_interaction_values(X[:100])
            
            if isinstance(interaction_values, list):
                interaction_values = interaction_values[1]
            
            # Average interaction effects
            mean_interactions = np.abs(interaction_values).mean(axis=0)
            
            # Get top interactions
            interactions = []
            n_features = len(self.feature_names)
            
            for i in range(n_features):
                for j in range(i + 1, n_features):
                    interactions.append({
                        'feature_1': self.feature_names[i],
                        'feature_2': self.feature_names[j],
                        'interaction_strength': mean_interactions[i, j]
                    })
            
            df = pd.DataFrame(interactions)
            df = df.sort_values('interaction_strength', ascending=False)
            
            return df.head(max_interactions)
        
        except Exception as e:
            logger.warning(f"Could not compute interactions: {e}")
            return pd.DataFrame()
    
    def partial_dependence(
        self,
        X: np.ndarray,
        feature: str,
        grid_points: int = 50
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute partial dependence for a feature.
        
        Args:
            X: Feature array
            feature: Feature name
            grid_points: Number of grid points
        
        Returns:
            Tuple of (feature values, partial dependence values)
        """
        if feature not in self.feature_names:
            raise ValueError(f"Feature {feature} not found")
        
        feature_idx = self.feature_names.index(feature)
        
        # Create grid
        feature_values = X[:, feature_idx]
        grid = np.linspace(feature_values.min(), feature_values.max(), grid_points)
        
        # Compute partial dependence
        pd_values = []
        
        for val in grid:
            X_modified = X.copy()
            X_modified[:, feature_idx] = val
            
            if hasattr(self.model, 'predict_proba'):
                predictions = self.model.predict_proba(X_modified)[:, 1]
            else:
                predictions = self.model.predict(X_modified)
            
            pd_values.append(predictions.mean())
        
        return grid, np.array(pd_values)
    
    def accumulated_local_effects(
        self,
        X: np.ndarray,
        feature: str,
        n_bins: int = 20
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Accumulated Local Effects (ALE) for a feature.
        ALE is more robust to correlated features than PDP.
        
        Args:
            X: Feature array
            feature: Feature name
            n_bins: Number of bins
        
        Returns:
            Tuple of (bin centers, ALE values)
        """
        if feature not in self.feature_names:
            raise ValueError(f"Feature {feature} not found")
        
        feature_idx = self.feature_names.index(feature)
        feature_values = X[:, feature_idx]
        
        # Create bins
        percentiles = np.percentile(feature_values, np.linspace(0, 100, n_bins + 1))
        bin_edges = np.unique(percentiles)
        
        ale_values = [0]  # Start at 0
        
        for i in range(len(bin_edges) - 1):
            # Find samples in this bin
            mask = (feature_values >= bin_edges[i]) & (feature_values < bin_edges[i + 1])
            if i == len(bin_edges) - 2:
                mask = (feature_values >= bin_edges[i]) & (feature_values <= bin_edges[i + 1])
            
            if mask.sum() == 0:
                ale_values.append(ale_values[-1])
                continue
            
            X_bin = X[mask]
            
            # Compute local effect
            X_lower = X_bin.copy()
            X_upper = X_bin.copy()
            X_lower[:, feature_idx] = bin_edges[i]
            X_upper[:, feature_idx] = bin_edges[i + 1]
            
            if hasattr(self.model, 'predict_proba'):
                pred_lower = self.model.predict_proba(X_lower)[:, 1]
                pred_upper = self.model.predict_proba(X_upper)[:, 1]
            else:
                pred_lower = self.model.predict(X_lower)
                pred_upper = self.model.predict(X_upper)
            
            local_effect = (pred_upper - pred_lower).mean()
            ale_values.append(ale_values[-1] + local_effect)
        
        # Center ALE
        ale_values = np.array(ale_values)
        ale_values = ale_values - ale_values.mean()
        
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        return bin_centers, ale_values[1:]


class CausalFeatureAttribution:
    """
    Distinguish predictive importance from causal effects.
    Critical for interpreting behavioral interventions.
    """
    
    def __init__(
        self,
        prediction_model: Any,
        causal_dag: Any,
        feature_names: List[str]
    ):
        """
        Initialize causal attribution.
        
        Args:
            prediction_model: Trained prediction model
            causal_dag: Causal DAG structure
            feature_names: Feature names
        """
        self.model = prediction_model
        self.dag = causal_dag
        self.feature_names = feature_names
    
    def classify_features(self) -> Dict[str, List[str]]:
        """
        Classify features by their causal role.
        
        Returns:
            Dictionary mapping role to feature list
        """
        classification = {
            'confounders': [],
            'mediators': [],
            'exposures': [],
            'instruments': [],
            'outcome_proxies': [],
            'unknown': []
        }
        
        if self.dag is None:
            classification['unknown'] = self.feature_names
            return classification
        
        for feature in self.feature_names:
            if feature in self.dag.nodes:
                node = self.dag.nodes[feature]
                node_type = node.node_type.value
                
                if node_type == 'confounder':
                    classification['confounders'].append(feature)
                elif node_type == 'mediator':
                    classification['mediators'].append(feature)
                elif node_type == 'exposure':
                    classification['exposures'].append(feature)
                elif node_type == 'instrumental':
                    classification['instruments'].append(feature)
                else:
                    classification['unknown'].append(feature)
            else:
                classification['unknown'].append(feature)
        
        return classification
    
    def predictive_vs_causal_importance(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> pd.DataFrame:
        """
        Compare predictive importance with causal importance.
        
        Args:
            X: Feature array
            y: Outcome array
        
        Returns:
            DataFrame comparing predictive and causal importance
        """
        # Predictive importance (SHAP-based)
        interpreter = ModelInterpreter(self.model, self.feature_names)
        interpreter.compute_shap_values(X)
        predictive_importance = interpreter.get_feature_importance()
        
        # Causal importance (based on DAG structure)
        causal_importance = self._estimate_causal_importance(X, y)
        
        # Merge
        result = predictive_importance.merge(
            causal_importance,
            on='feature',
            how='left'
        )
        
        # Add causal role
        classification = self.classify_features()
        role_map = {}
        for role, features in classification.items():
            for f in features:
                role_map[f] = role
        
        result['causal_role'] = result['feature'].map(role_map)
        
        # Flag potential confounding
        result['potential_confounding'] = (
            (result['importance'] > result['importance'].median()) &
            (result['causal_role'] == 'confounders')
        )
        
        return result
    
    def _estimate_causal_importance(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> pd.DataFrame:
        """Estimate causal importance using simple methods."""
        from sklearn.linear_model import LogisticRegression
        
        # Fit logistic regression for coefficient-based importance
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr.fit(X, y)
        
        # Standardize coefficients
        coefs = lr.coef_[0]
        std_coefs = coefs * X.std(axis=0)
        
        return pd.DataFrame({
            'feature': self.feature_names,
            'causal_importance': np.abs(std_coefs),
            'causal_direction': np.sign(coefs)
        })
    
    def identify_confounded_effects(
        self,
        X: np.ndarray,
        treatment_feature: str,
        outcome_col: np.ndarray
    ) -> Dict[str, Any]:
        """
        Identify potential confounding in treatment effect estimation.
        
        Args:
            X: Feature array
            treatment_feature: Feature to analyze
            outcome_col: Outcome array
        
        Returns:
            Dictionary with confounding analysis
        """
        if treatment_feature not in self.feature_names:
            raise ValueError(f"Feature {treatment_feature} not found")
        
        treatment_idx = self.feature_names.index(treatment_feature)
        treatment = X[:, treatment_idx]
        
        # Naive association
        from scipy import stats
        correlation, p_value = stats.pearsonr(treatment, outcome_col)
        
        # Identify potential confounders
        confounders = []
        if self.dag is not None:
            adjustment_set = self.dag.get_minimal_adjustment_set(
                treatment_feature, 'cvd_outcome'
            )
            confounders = list(adjustment_set)
        
        # Adjusted association
        if confounders:
            confounder_indices = [
                self.feature_names.index(c) 
                for c in confounders 
                if c in self.feature_names
            ]
            
            if confounder_indices:
                from sklearn.linear_model import LogisticRegression
                
                # Unadjusted
                X_unadj = treatment.reshape(-1, 1)
                lr_unadj = LogisticRegression(max_iter=1000)
                lr_unadj.fit(X_unadj, outcome_col)
                unadj_coef = lr_unadj.coef_[0][0]
                
                # Adjusted
                X_adj = np.column_stack([treatment, X[:, confounder_indices]])
                lr_adj = LogisticRegression(max_iter=1000)
                lr_adj.fit(X_adj, outcome_col)
                adj_coef = lr_adj.coef_[0][0]
                
                confounding_bias = unadj_coef - adj_coef
            else:
                unadj_coef = correlation
                adj_coef = correlation
                confounding_bias = 0
        else:
            unadj_coef = correlation
            adj_coef = correlation
            confounding_bias = 0
        
        return {
            'treatment': treatment_feature,
            'naive_correlation': correlation,
            'p_value': p_value,
            'unadjusted_coefficient': unadj_coef,
            'adjusted_coefficient': adj_coef,
            'confounding_bias': confounding_bias,
            'identified_confounders': confounders,
            'confounding_detected': abs(confounding_bias) > 0.1 * abs(unadj_coef)
        }


if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    
    # Generate test data
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=10,
        random_state=42
    )
    
    feature_names = [f'feature_{i}' for i in range(20)]
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X, y)
    
    print("=== Model Interpretability Test ===")
    
    # Create interpreter
    interpreter = ModelInterpreter(model, feature_names)
    
    # Compute SHAP values
    print("\nComputing SHAP values...")
    shap_values = interpreter.compute_shap_values(X[:200])
    
    # Feature importance
    print("\n=== Feature Importance ===")
    importance = interpreter.get_feature_importance()
    print(importance.head(10))
    
    # Individual explanation
    print("\n=== Individual Explanation (sample 0) ===")
    individual = interpreter.get_individual_explanation(X, 0)
    print(individual.head(10))
    
    # Partial dependence
    print("\n=== Partial Dependence ===")
    grid, pd_values = interpreter.partial_dependence(X, 'feature_0')
    print(f"Feature 0 PD range: {pd_values.min():.3f} to {pd_values.max():.3f}")
