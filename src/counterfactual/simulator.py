"""
Counterfactual simulator for CVD risk prediction.
Simulates the effect of behavioral interventions on individual CVD risk.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging

from .causal_model import CausalModel, CausalForest
from .interventions import BehavioralIntervention, InterventionBundle, InterventionLibrary

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CounterfactualSimulator:
    """
    Simulate counterfactual outcomes under behavioral interventions.
    Uses trained prediction models to estimate risk changes.
    """
    
    def __init__(
        self,
        prediction_model: Any,
        feature_names: List[str],
        causal_model: Optional[CausalModel] = None
    ):
        """
        Initialize counterfactual simulator.
        
        Args:
            prediction_model: Trained CVD risk prediction model
            feature_names: List of feature names
            causal_model: Optional causal model for treatment effects
        """
        self.prediction_model = prediction_model
        self.feature_names = feature_names
        self.causal_model = causal_model
        self.simulation_results = []
    
    def simulate_intervention(
        self,
        X: np.ndarray,
        intervention: BehavioralIntervention,
        relative: bool = False
    ) -> Dict[str, Any]:
        """
        Simulate the effect of a single intervention.
        
        Args:
            X: Feature array (original)
            intervention: Intervention to apply
            relative: Whether to apply relative changes
        
        Returns:
            Dictionary with simulation results
        """
        # Find target variable index
        if intervention.target_variable not in self.feature_names:
            logger.warning(
                f"Target variable '{intervention.target_variable}' not found in features"
            )
            return {
                'intervention': intervention.name,
                'error': 'Target variable not found'
            }
        
        var_idx = self.feature_names.index(intervention.target_variable)
        
        # Create counterfactual features
        X_cf = X.copy()
        
        if relative:
            X_cf[:, var_idx] = np.array([
                intervention.apply_relative(v) for v in X[:, var_idx]
            ])
        else:
            X_cf[:, var_idx] = np.array([
                intervention.apply(v) for v in X[:, var_idx]
            ])
        
        # Get predictions
        proba_original = self.prediction_model.predict_proba(X)[:, 1]
        proba_cf = self.prediction_model.predict_proba(X_cf)[:, 1]
        
        # Calculate effects
        individual_effects = proba_original - proba_cf  # Positive = risk reduction
        
        results = {
            'intervention': intervention.name,
            'target_variable': intervention.target_variable,
            'description': intervention.description,
            'n_samples': len(X),
            'original_risk_mean': proba_original.mean(),
            'counterfactual_risk_mean': proba_cf.mean(),
            'absolute_risk_reduction': individual_effects.mean(),
            'relative_risk_reduction': (
                individual_effects.mean() / proba_original.mean()
                if proba_original.mean() > 0 else 0
            ),
            'number_needed_to_treat': (
                1 / individual_effects.mean()
                if individual_effects.mean() > 0 else float('inf')
            ),
            'individual_effects': individual_effects,
            'effect_std': individual_effects.std(),
            'effect_min': individual_effects.min(),
            'effect_max': individual_effects.max(),
            'pct_benefiting': (individual_effects > 0).mean(),
        }
        
        self.simulation_results.append(results)
        
        return results
    
    def simulate_bundle(
        self,
        X: np.ndarray,
        bundle: InterventionBundle,
        relative: bool = False
    ) -> Dict[str, Any]:
        """
        Simulate the effect of an intervention bundle.
        
        Args:
            X: Feature array
            bundle: Intervention bundle
            relative: Whether to apply relative changes
        
        Returns:
            Dictionary with simulation results
        """
        # Apply all interventions
        X_cf = X.copy()
        
        for intervention in bundle.interventions:
            if intervention.target_variable not in self.feature_names:
                continue
            
            var_idx = self.feature_names.index(intervention.target_variable)
            
            if relative:
                X_cf[:, var_idx] = np.array([
                    intervention.apply_relative(v) for v in X_cf[:, var_idx]
                ])
            else:
                X_cf[:, var_idx] = np.array([
                    intervention.apply(v) for v in X_cf[:, var_idx]
                ])
        
        # Get predictions
        proba_original = self.prediction_model.predict_proba(X)[:, 1]
        proba_cf = self.prediction_model.predict_proba(X_cf)[:, 1]
        
        individual_effects = proba_original - proba_cf
        
        results = {
            'bundle': bundle.name,
            'description': bundle.description,
            'interventions': [i.name for i in bundle.interventions],
            'n_samples': len(X),
            'original_risk_mean': proba_original.mean(),
            'counterfactual_risk_mean': proba_cf.mean(),
            'absolute_risk_reduction': individual_effects.mean(),
            'relative_risk_reduction': (
                individual_effects.mean() / proba_original.mean()
                if proba_original.mean() > 0 else 0
            ),
            'number_needed_to_treat': (
                1 / individual_effects.mean()
                if individual_effects.mean() > 0 else float('inf')
            ),
            'individual_effects': individual_effects,
            'effect_std': individual_effects.std(),
            'pct_benefiting': (individual_effects > 0).mean(),
        }
        
        return results
    
    def simulate_all_interventions(
        self,
        X: np.ndarray,
        relative: bool = False
    ) -> pd.DataFrame:
        """
        Simulate all predefined interventions.
        
        Args:
            X: Feature array
            relative: Whether to apply relative changes
        
        Returns:
            DataFrame with results for all interventions
        """
        results = []
        
        for intervention in InterventionLibrary.get_all_interventions():
            result = self.simulate_intervention(X, intervention, relative)
            if 'error' not in result:
                results.append({
                    'intervention': result['intervention'],
                    'target_variable': result['target_variable'],
                    'original_risk': result['original_risk_mean'],
                    'counterfactual_risk': result['counterfactual_risk_mean'],
                    'absolute_risk_reduction': result['absolute_risk_reduction'],
                    'relative_risk_reduction': result['relative_risk_reduction'],
                    'nnt': result['number_needed_to_treat'],
                    'pct_benefiting': result['pct_benefiting'],
                })
        
        df = pd.DataFrame(results)
        df = df.sort_values('absolute_risk_reduction', ascending=False)
        
        return df
    
    def identify_optimal_intervention(
        self,
        X: np.ndarray,
        individual_idx: int = None
    ) -> Dict[str, Any]:
        """
        Identify the optimal intervention for an individual or population.
        
        Args:
            X: Feature array
            individual_idx: Optional index for individual analysis
        
        Returns:
            Dictionary with optimal intervention details
        """
        if individual_idx is not None:
            X_individual = X[individual_idx:individual_idx + 1]
        else:
            X_individual = X
        
        best_intervention = None
        best_reduction = 0
        all_results = []
        
        for intervention in InterventionLibrary.get_all_interventions():
            result = self.simulate_intervention(X_individual, intervention)
            
            if 'error' not in result:
                all_results.append(result)
                
                if result['absolute_risk_reduction'] > best_reduction:
                    best_reduction = result['absolute_risk_reduction']
                    best_intervention = result
        
        return {
            'optimal_intervention': best_intervention,
            'all_interventions': all_results,
            'individual_idx': individual_idx
        }
    
    def stratified_analysis(
        self,
        X: np.ndarray,
        stratify_by: str,
        intervention: BehavioralIntervention,
        n_strata: int = 4
    ) -> pd.DataFrame:
        """
        Analyze intervention effects stratified by a variable.
        
        Args:
            X: Feature array
            stratify_by: Variable to stratify by
            intervention: Intervention to analyze
            n_strata: Number of strata
        
        Returns:
            DataFrame with stratified results
        """
        if stratify_by not in self.feature_names:
            raise ValueError(f"Variable '{stratify_by}' not found in features")
        
        var_idx = self.feature_names.index(stratify_by)
        values = X[:, var_idx]
        
        # Create strata
        percentiles = np.percentile(values, np.linspace(0, 100, n_strata + 1))
        strata_labels = []
        
        for i in range(n_strata):
            lower = percentiles[i]
            upper = percentiles[i + 1]
            strata_labels.append(f"{lower:.1f}-{upper:.1f}")
        
        results = []
        
        for i in range(n_strata):
            lower = percentiles[i]
            upper = percentiles[i + 1]
            
            if i == n_strata - 1:
                mask = (values >= lower) & (values <= upper)
            else:
                mask = (values >= lower) & (values < upper)
            
            X_stratum = X[mask]
            
            if len(X_stratum) > 0:
                result = self.simulate_intervention(X_stratum, intervention)
                
                if 'error' not in result:
                    results.append({
                        'stratum': strata_labels[i],
                        'n_samples': len(X_stratum),
                        'original_risk': result['original_risk_mean'],
                        'counterfactual_risk': result['counterfactual_risk_mean'],
                        'absolute_risk_reduction': result['absolute_risk_reduction'],
                        'relative_risk_reduction': result['relative_risk_reduction'],
                    })
        
        return pd.DataFrame(results)
    
    def dose_response_analysis(
        self,
        X: np.ndarray,
        target_variable: str,
        dose_levels: List[float]
    ) -> pd.DataFrame:
        """
        Analyze dose-response relationship for an intervention.
        
        Args:
            X: Feature array
            target_variable: Variable to modify
            dose_levels: List of dose levels (absolute changes)
        
        Returns:
            DataFrame with dose-response results
        """
        if target_variable not in self.feature_names:
            raise ValueError(f"Variable '{target_variable}' not found")
        
        var_idx = self.feature_names.index(target_variable)
        proba_original = self.prediction_model.predict_proba(X)[:, 1]
        
        results = []
        
        for dose in dose_levels:
            X_cf = X.copy()
            X_cf[:, var_idx] = X[:, var_idx] + dose
            
            proba_cf = self.prediction_model.predict_proba(X_cf)[:, 1]
            effect = proba_original - proba_cf
            
            results.append({
                'dose': dose,
                'original_risk': proba_original.mean(),
                'counterfactual_risk': proba_cf.mean(),
                'absolute_risk_reduction': effect.mean(),
                'relative_risk_reduction': effect.mean() / proba_original.mean() if proba_original.mean() > 0 else 0,
            })
        
        return pd.DataFrame(results)
    
    def get_summary_report(self) -> pd.DataFrame:
        """Get summary of all simulations run."""
        if not self.simulation_results:
            return pd.DataFrame()
        
        summary = []
        for result in self.simulation_results:
            summary.append({
                'intervention': result.get('intervention', result.get('bundle', 'Unknown')),
                'absolute_risk_reduction': result['absolute_risk_reduction'],
                'relative_risk_reduction': result['relative_risk_reduction'],
                'nnt': result['number_needed_to_treat'],
                'pct_benefiting': result['pct_benefiting'],
            })
        
        return pd.DataFrame(summary)


def run_counterfactual_analysis(
    model: Any,
    X: np.ndarray,
    feature_names: List[str]
) -> Dict[str, Any]:
    """
    Run comprehensive counterfactual analysis.
    
    Args:
        model: Trained prediction model
        X: Feature array
        feature_names: Feature names
    
    Returns:
        Dictionary with analysis results
    """
    simulator = CounterfactualSimulator(model, feature_names)
    
    # Simulate all interventions
    logger.info("Simulating all interventions...")
    all_interventions = simulator.simulate_all_interventions(X)
    
    # Find optimal intervention
    logger.info("Identifying optimal interventions...")
    optimal = simulator.identify_optimal_intervention(X)
    
    # Analyze top intervention by risk strata
    if len(all_interventions) > 0:
        top_intervention_name = all_interventions.iloc[0]['intervention']
        top_intervention = InterventionLibrary.get_intervention_by_name(top_intervention_name)
        
        if top_intervention and 'age' in feature_names:
            logger.info("Running stratified analysis by age...")
            stratified = simulator.stratified_analysis(
                X, 'age', top_intervention, n_strata=4
            )
        else:
            stratified = None
    else:
        stratified = None
    
    return {
        'all_interventions': all_interventions,
        'optimal_intervention': optimal,
        'stratified_analysis': stratified,
        'summary': simulator.get_summary_report()
    }


if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    
    # Generate synthetic data
    np.random.seed(42)
    
    feature_names = [
        'age', 'bmi', 'systolic_bp', 'total_cholesterol', 'smoker',
        'avg_daily_steps', 'diet_quality_score', 'avg_sleep_duration',
        'avg_stress_score', 'pct_unhealthy_spending'
    ]
    
    n_samples = 1000
    n_features = len(feature_names)
    
    X = np.random.randn(n_samples, n_features)
    
    # Scale features to realistic ranges
    X[:, 0] = X[:, 0] * 10 + 50  # age
    X[:, 1] = X[:, 1] * 4 + 26   # bmi
    X[:, 2] = X[:, 2] * 15 + 125  # systolic_bp
    X[:, 3] = X[:, 3] * 30 + 200  # total_cholesterol
    X[:, 4] = (X[:, 4] > 0.5).astype(float)  # smoker
    X[:, 5] = X[:, 5] * 3000 + 7000  # steps
    X[:, 6] = X[:, 6] * 15 + 60  # diet_quality
    X[:, 7] = X[:, 7] * 1 + 7  # sleep
    X[:, 8] = X[:, 8] * 15 + 50  # stress
    X[:, 9] = np.abs(X[:, 9]) * 0.1 + 0.2  # unhealthy spending
    
    # Generate outcome
    risk = (
        0.02 * (X[:, 0] - 40) +
        0.05 * (X[:, 1] - 22) +
        0.03 * (X[:, 2] - 110) +
        0.01 * (X[:, 3] - 180) +
        0.3 * X[:, 4] -
        0.00005 * X[:, 5] -
        0.005 * X[:, 6] +
        0.02 * X[:, 8] +
        0.5 * X[:, 9]
    )
    prob = 1 / (1 + np.exp(-risk + 1))
    y = np.random.binomial(1, prob)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X, y)
    
    print("=== Counterfactual Analysis ===")
    results = run_counterfactual_analysis(model, X, feature_names)
    
    print("\n=== All Interventions (sorted by effect) ===")
    print(results['all_interventions'].to_string())
    
    print("\n=== Optimal Intervention ===")
    opt = results['optimal_intervention']['optimal_intervention']
    if opt:
        print(f"Name: {opt['intervention']}")
        print(f"Absolute Risk Reduction: {opt['absolute_risk_reduction']:.4f}")
        print(f"Relative Risk Reduction: {opt['relative_risk_reduction']:.2%}")
        print(f"NNT: {opt['number_needed_to_treat']:.1f}")
