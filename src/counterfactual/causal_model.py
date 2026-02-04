"""
Causal inference models for CVD risk analysis.
Implements structural causal models and treatment effect estimation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CausalModel:
    """
    Causal model for estimating treatment effects on CVD risk.
    Supports multiple causal inference methods.
    """
    
    def __init__(self, method: str = 'doubly_robust'):
        """
        Initialize causal model.
        
        Args:
            method: Causal inference method
                - 'ipw': Inverse Probability Weighting
                - 'outcome_regression': Outcome regression
                - 'doubly_robust': Doubly robust estimation
                - 'matching': Propensity score matching
        """
        self.method = method
        self.propensity_model = None
        self.outcome_model = None
        self.is_fitted = False
    
    def fit(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> 'CausalModel':
        """
        Fit causal model.
        
        Args:
            X: Confounders/features
            treatment: Binary treatment indicator
            outcome: Outcome variable
            feature_names: Optional feature names
        
        Returns:
            Self for chaining
        """
        self.feature_names = feature_names
        self.n_features = X.shape[1]
        
        # Fit propensity score model
        logger.info("Fitting propensity score model")
        self.propensity_model = LogisticRegression(max_iter=1000, random_state=42)
        self.propensity_model.fit(X, treatment)
        
        # Fit outcome models for treated and control
        logger.info("Fitting outcome models")
        self.outcome_model_treated = RandomForestClassifier(
            n_estimators=100, max_depth=6, random_state=42
        )
        self.outcome_model_control = RandomForestClassifier(
            n_estimators=100, max_depth=6, random_state=42
        )
        
        treated_mask = treatment == 1
        control_mask = treatment == 0
        
        if treated_mask.sum() > 0:
            self.outcome_model_treated.fit(X[treated_mask], outcome[treated_mask])
        if control_mask.sum() > 0:
            self.outcome_model_control.fit(X[control_mask], outcome[control_mask])
        
        self.is_fitted = True
        logger.info("Causal model fitted successfully")
        
        return self
    
    def estimate_ate(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray
    ) -> Dict[str, float]:
        """
        Estimate Average Treatment Effect (ATE).
        
        Args:
            X: Features
            treatment: Treatment indicator
            outcome: Outcome
        
        Returns:
            Dictionary with ATE estimate and confidence interval
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before estimation")
        
        if self.method == 'ipw':
            return self._estimate_ate_ipw(X, treatment, outcome)
        elif self.method == 'outcome_regression':
            return self._estimate_ate_outcome_regression(X)
        elif self.method == 'doubly_robust':
            return self._estimate_ate_doubly_robust(X, treatment, outcome)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _estimate_ate_ipw(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray
    ) -> Dict[str, float]:
        """Inverse Probability Weighting estimator."""
        # Get propensity scores
        propensity = self.propensity_model.predict_proba(X)[:, 1]
        propensity = np.clip(propensity, 0.01, 0.99)  # Clip for stability
        
        # IPW weights
        weights_treated = treatment / propensity
        weights_control = (1 - treatment) / (1 - propensity)
        
        # Weighted outcomes
        y1_weighted = (outcome * weights_treated).sum() / weights_treated.sum()
        y0_weighted = (outcome * weights_control).sum() / weights_control.sum()
        
        ate = y1_weighted - y0_weighted
        
        # Bootstrap confidence interval
        ate_bootstrap = self._bootstrap_ate(
            X, treatment, outcome, self._estimate_ate_ipw_single, n_bootstrap=100
        )
        
        return {
            'ate': ate,
            'ate_lower': np.percentile(ate_bootstrap, 2.5),
            'ate_upper': np.percentile(ate_bootstrap, 97.5),
            'std': np.std(ate_bootstrap)
        }
    
    def _estimate_ate_ipw_single(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray
    ) -> float:
        """Single IPW estimate for bootstrapping."""
        propensity = self.propensity_model.predict_proba(X)[:, 1]
        propensity = np.clip(propensity, 0.01, 0.99)
        
        weights_treated = treatment / propensity
        weights_control = (1 - treatment) / (1 - propensity)
        
        y1 = (outcome * weights_treated).sum() / weights_treated.sum()
        y0 = (outcome * weights_control).sum() / weights_control.sum()
        
        return y1 - y0
    
    def _estimate_ate_outcome_regression(self, X: np.ndarray) -> Dict[str, float]:
        """Outcome regression estimator."""
        # Predict potential outcomes
        y1_pred = self.outcome_model_treated.predict_proba(X)[:, 1]
        y0_pred = self.outcome_model_control.predict_proba(X)[:, 1]
        
        # Individual treatment effects
        ite = y1_pred - y0_pred
        ate = ite.mean()
        
        return {
            'ate': ate,
            'ate_lower': ate - 1.96 * ite.std() / np.sqrt(len(ite)),
            'ate_upper': ate + 1.96 * ite.std() / np.sqrt(len(ite)),
            'std': ite.std()
        }
    
    def _estimate_ate_doubly_robust(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray
    ) -> Dict[str, float]:
        """Doubly robust estimator (AIPW)."""
        # Propensity scores
        propensity = self.propensity_model.predict_proba(X)[:, 1]
        propensity = np.clip(propensity, 0.01, 0.99)
        
        # Predicted outcomes
        mu1 = self.outcome_model_treated.predict_proba(X)[:, 1]
        mu0 = self.outcome_model_control.predict_proba(X)[:, 1]
        
        # Doubly robust scores
        dr_treated = mu1 + treatment * (outcome - mu1) / propensity
        dr_control = mu0 + (1 - treatment) * (outcome - mu0) / (1 - propensity)
        
        ate = (dr_treated - dr_control).mean()
        std = (dr_treated - dr_control).std() / np.sqrt(len(X))
        
        return {
            'ate': ate,
            'ate_lower': ate - 1.96 * std,
            'ate_upper': ate + 1.96 * std,
            'std': std * np.sqrt(len(X))
        }
    
    def _bootstrap_ate(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray,
        estimator_func,
        n_bootstrap: int = 100
    ) -> np.ndarray:
        """Bootstrap confidence interval for ATE."""
        n = len(X)
        ate_samples = []
        
        for _ in range(n_bootstrap):
            idx = np.random.choice(n, n, replace=True)
            ate = estimator_func(X[idx], treatment[idx], outcome[idx])
            ate_samples.append(ate)
        
        return np.array(ate_samples)
    
    def estimate_cate(
        self,
        X: np.ndarray,
        treatment: np.ndarray = None,
        outcome: np.ndarray = None
    ) -> np.ndarray:
        """
        Estimate Conditional Average Treatment Effect (CATE).
        Individual-level treatment effects.
        
        Args:
            X: Features
            treatment: Optional treatment indicator
            outcome: Optional outcome
        
        Returns:
            Array of individual treatment effects
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before estimation")
        
        # Predict potential outcomes
        y1_pred = self.outcome_model_treated.predict_proba(X)[:, 1]
        y0_pred = self.outcome_model_control.predict_proba(X)[:, 1]
        
        cate = y1_pred - y0_pred
        
        return cate
    
    def get_propensity_scores(self, X: np.ndarray) -> np.ndarray:
        """Get propensity scores for observations."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted")
        return self.propensity_model.predict_proba(X)[:, 1]


class CausalForest:
    """
    Causal Forest for heterogeneous treatment effect estimation.
    Wrapper around econml's CausalForest if available.
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 6):
        """
        Initialize Causal Forest.
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model = None
        self.is_fitted = False
        
        self._check_dependencies()
    
    def _check_dependencies(self):
        """Check if econml is available."""
        self.econml_available = False
        try:
            from econml.dml import CausalForestDML
            self.econml_available = True
        except ImportError:
            logger.warning("econml not installed. Using fallback implementation.")
    
    def fit(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray
    ) -> 'CausalForest':
        """
        Fit Causal Forest model.
        
        Args:
            X: Features/confounders
            treatment: Treatment indicator
            outcome: Outcome variable
        
        Returns:
            Self for chaining
        """
        if self.econml_available:
            from econml.dml import CausalForestDML
            
            self.model = CausalForestDML(
                model_y=RandomForestRegressor(n_estimators=50, max_depth=4),
                model_t=RandomForestClassifier(n_estimators=50, max_depth=4),
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=42
            )
            
            self.model.fit(outcome, treatment, X=X)
        else:
            # Fallback: simple T-learner
            self.model = self._fit_t_learner(X, treatment, outcome)
        
        self.is_fitted = True
        return self
    
    def _fit_t_learner(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray
    ) -> Dict:
        """Fallback T-learner implementation."""
        treated_mask = treatment == 1
        control_mask = treatment == 0
        
        model_treated = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=42
        )
        model_control = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=42
        )
        
        model_treated.fit(X[treated_mask], outcome[treated_mask])
        model_control.fit(X[control_mask], outcome[control_mask])
        
        return {
            'treated': model_treated,
            'control': model_control
        }
    
    def estimate_cate(self, X: np.ndarray) -> np.ndarray:
        """
        Estimate Conditional Average Treatment Effect.
        
        Args:
            X: Features
        
        Returns:
            Individual treatment effects
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted")
        
        if self.econml_available:
            return self.model.effect(X)
        else:
            y1 = self.model['treated'].predict(X)
            y0 = self.model['control'].predict(X)
            return y1 - y0
    
    def estimate_ate(self, X: np.ndarray) -> Dict[str, float]:
        """Estimate Average Treatment Effect."""
        cate = self.estimate_cate(X)
        ate = cate.mean()
        std = cate.std()
        
        return {
            'ate': ate,
            'ate_lower': ate - 1.96 * std / np.sqrt(len(X)),
            'ate_upper': ate + 1.96 * std / np.sqrt(len(X)),
            'std': std
        }


if __name__ == "__main__":
    # Generate synthetic data with treatment effect
    np.random.seed(42)
    n = 2000
    
    # Confounders
    X = np.random.randn(n, 5)
    
    # Treatment assignment (depends on X)
    propensity = 1 / (1 + np.exp(-0.5 * X[:, 0] - 0.3 * X[:, 1]))
    treatment = np.random.binomial(1, propensity)
    
    # Outcome (with treatment effect)
    true_ate = 0.3
    outcome_prob = 0.2 + 0.1 * X[:, 0] + true_ate * treatment
    outcome_prob = np.clip(outcome_prob, 0.01, 0.99)
    outcome = np.random.binomial(1, outcome_prob)
    
    print(f"True ATE: {true_ate}")
    print(f"Naive difference: {outcome[treatment == 1].mean() - outcome[treatment == 0].mean():.4f}")
    
    print("\n=== Testing Causal Model (Doubly Robust) ===")
    model = CausalModel(method='doubly_robust')
    model.fit(X, treatment, outcome)
    
    ate_result = model.estimate_ate(X, treatment, outcome)
    print(f"Estimated ATE: {ate_result['ate']:.4f}")
    print(f"95% CI: [{ate_result['ate_lower']:.4f}, {ate_result['ate_upper']:.4f}]")
    
    print("\n=== Testing IPW ===")
    model_ipw = CausalModel(method='ipw')
    model_ipw.fit(X, treatment, outcome)
    
    ate_ipw = model_ipw.estimate_ate(X, treatment, outcome)
    print(f"IPW ATE: {ate_ipw['ate']:.4f}")
    
    print("\n=== Testing Causal Forest ===")
    cf = CausalForest()
    cf.fit(X, treatment, outcome)
    
    ate_cf = cf.estimate_ate(X)
    print(f"Causal Forest ATE: {ate_cf['ate']:.4f}")
