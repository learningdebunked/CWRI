"""
Ablation Study Framework for CVD Risk Prediction.

Systematically evaluates the contribution of different feature groups
and model components to overall performance.

Key analyses:
- Feature group ablation (behavioral vs clinical)
- Model component ablation
- Data source contribution
- Incremental feature addition
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from sklearn.base import clone
import logging
from itertools import combinations

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureGroupDefinition:
    """Define feature groups for ablation studies."""
    
    # Standard feature groups for CVD prediction
    DEMOGRAPHIC = [
        'age', 'sex', 'ethnicity', 'education', 'employment',
        'townsend_deprivation', 'socioeconomic_status'
    ]
    
    CLINICAL_MEASUREMENTS = [
        'bmi', 'systolic_bp', 'diastolic_bp', 'waist_circumference',
        'hip_circumference', 'waist_hip_ratio', 'weight', 'height'
    ]
    
    BIOMARKERS = [
        'total_cholesterol', 'hdl_cholesterol', 'ldl_cholesterol',
        'triglycerides', 'glucose', 'hba1c', 'crp', 'inflammation'
    ]
    
    LIFESTYLE = [
        'smoking_status', 'smoking_current', 'smoking_previous',
        'alcohol_frequency', 'alcohol_daily', 'physical_activity_met',
        'sleep_duration', 'diet_quality_score'
    ]
    
    BEHAVIORAL_TRANSACTION = [
        'healthy_food_ratio', 'unhealthy_food_ratio', 'diet_diversity_score',
        'monthly_food_spend', 'fruits_vegetables_spend', 'processed_food_spend',
        'fast_food_spend', 'alcohol_spend', 'transactions_per_month'
    ]
    
    BEHAVIORAL_WEARABLE = [
        'daily_steps', 'avg_daily_steps', 'mvpa_minutes', 'sedentary_hours',
        'sleep_efficiency', 'avg_acceleration_mg', 'morning_activity',
        'evening_activity', 'weekend_activity_ratio', 'avg_active_minutes',
        'pct_steps_goal_met', 'avg_sleep_duration', 'avg_sleep_quality'
    ]
    
    MEDICAL_HISTORY = [
        'diabetes', 'hypertension', 'family_history', 'cvd_family_history',
        'bp_treatment', 'medication_use'
    ]
    
    @classmethod
    def get_all_groups(cls) -> Dict[str, List[str]]:
        """Get all feature groups."""
        return {
            'demographic': cls.DEMOGRAPHIC,
            'clinical': cls.CLINICAL_MEASUREMENTS,
            'biomarkers': cls.BIOMARKERS,
            'lifestyle': cls.LIFESTYLE,
            'transaction': cls.BEHAVIORAL_TRANSACTION,
            'wearable': cls.BEHAVIORAL_WEARABLE,
            'medical_history': cls.MEDICAL_HISTORY
        }
    
    @classmethod
    def get_behavioral_groups(cls) -> Dict[str, List[str]]:
        """Get behavioral feature groups (novel data sources)."""
        return {
            'transaction': cls.BEHAVIORAL_TRANSACTION,
            'wearable': cls.BEHAVIORAL_WEARABLE
        }
    
    @classmethod
    def get_traditional_groups(cls) -> Dict[str, List[str]]:
        """Get traditional clinical feature groups."""
        return {
            'demographic': cls.DEMOGRAPHIC,
            'clinical': cls.CLINICAL_MEASUREMENTS,
            'biomarkers': cls.BIOMARKERS,
            'lifestyle': cls.LIFESTYLE,
            'medical_history': cls.MEDICAL_HISTORY
        }


class AblationStudy:
    """
    Comprehensive ablation study framework.
    """
    
    def __init__(
        self,
        model,
        feature_names: List[str],
        feature_groups: Dict[str, List[str]] = None,
        cv: int = 5,
        random_state: int = 42
    ):
        """
        Initialize ablation study.
        
        Args:
            model: Model to evaluate
            feature_names: List of all feature names
            feature_groups: Dictionary mapping group names to feature lists
            cv: Cross-validation folds
            random_state: Random seed
        """
        self.model = model
        self.feature_names = feature_names
        self.feature_groups = feature_groups or FeatureGroupDefinition.get_all_groups()
        self.cv = cv
        self.random_state = random_state
        
        # Map features to indices
        self.feature_to_idx = {f: i for i, f in enumerate(feature_names)}
        
        # Filter feature groups to only include available features
        self.available_groups = self._filter_available_groups()
        
        self.results = []
    
    def _filter_available_groups(self) -> Dict[str, List[str]]:
        """Filter feature groups to only include available features."""
        available = {}
        for group_name, features in self.feature_groups.items():
            available_features = [f for f in features if f in self.feature_to_idx]
            if available_features:
                available[group_name] = available_features
        return available
    
    def _get_feature_indices(self, features: List[str]) -> List[int]:
        """Get indices for a list of features."""
        return [self.feature_to_idx[f] for f in features if f in self.feature_to_idx]
    
    def _evaluate_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_indices: List[int],
        description: str
    ) -> Dict[str, Any]:
        """Evaluate model with specific features."""
        if not feature_indices:
            return {
                'description': description,
                'n_features': 0,
                'auc_roc': np.nan,
                'auc_pr': np.nan,
                'brier_score': np.nan
            }
        
        X_subset = X[:, feature_indices]
        
        cv = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        
        aucs = []
        aps = []
        briers = []
        
        for train_idx, val_idx in cv.split(X_subset, y):
            model = clone(self.model)
            model.fit(X_subset[train_idx], y[train_idx])
            
            y_prob = model.predict_proba(X_subset[val_idx])[:, 1]
            
            aucs.append(roc_auc_score(y[val_idx], y_prob))
            aps.append(average_precision_score(y[val_idx], y_prob))
            briers.append(brier_score_loss(y[val_idx], y_prob))
        
        return {
            'description': description,
            'n_features': len(feature_indices),
            'auc_roc': np.mean(aucs),
            'auc_roc_std': np.std(aucs),
            'auc_pr': np.mean(aps),
            'auc_pr_std': np.std(aps),
            'brier_score': np.mean(briers),
            'brier_score_std': np.std(briers)
        }
    
    def run_full_ablation(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> pd.DataFrame:
        """
        Run complete ablation study.
        
        Evaluates:
        1. Full model (all features)
        2. Each feature group alone
        3. Leave-one-group-out
        4. Incremental addition
        
        Args:
            X: Features
            y: Targets
            
        Returns:
            DataFrame with ablation results
        """
        results = []
        
        # 1. Full model
        logger.info("Evaluating full model...")
        all_indices = list(range(X.shape[1]))
        full_result = self._evaluate_features(X, y, all_indices, "Full Model")
        full_result['ablation_type'] = 'baseline'
        results.append(full_result)
        
        # 2. Each group alone
        logger.info("Evaluating individual feature groups...")
        for group_name, features in self.available_groups.items():
            indices = self._get_feature_indices(features)
            result = self._evaluate_features(X, y, indices, f"Only {group_name}")
            result['ablation_type'] = 'single_group'
            result['group'] = group_name
            results.append(result)
        
        # 3. Leave-one-group-out
        logger.info("Evaluating leave-one-group-out...")
        for group_name, features in self.available_groups.items():
            exclude_indices = set(self._get_feature_indices(features))
            include_indices = [i for i in all_indices if i not in exclude_indices]
            
            result = self._evaluate_features(X, y, include_indices, f"Without {group_name}")
            result['ablation_type'] = 'leave_one_out'
            result['group'] = group_name
            result['contribution'] = full_result['auc_roc'] - result['auc_roc']
            results.append(result)
        
        self.results = results
        return pd.DataFrame(results)
    
    def run_incremental_ablation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        group_order: List[str] = None
    ) -> pd.DataFrame:
        """
        Run incremental feature addition ablation.
        
        Args:
            X: Features
            y: Targets
            group_order: Order to add feature groups
            
        Returns:
            DataFrame with incremental results
        """
        if group_order is None:
            # Default order: traditional first, then behavioral
            group_order = ['demographic', 'clinical', 'biomarkers', 'lifestyle',
                          'medical_history', 'transaction', 'wearable']
        
        # Filter to available groups
        group_order = [g for g in group_order if g in self.available_groups]
        
        results = []
        cumulative_indices = []
        
        for i, group_name in enumerate(group_order):
            features = self.available_groups[group_name]
            new_indices = self._get_feature_indices(features)
            cumulative_indices.extend(new_indices)
            
            # Remove duplicates while preserving order
            cumulative_indices = list(dict.fromkeys(cumulative_indices))
            
            result = self._evaluate_features(
                X, y, cumulative_indices,
                f"Up to {group_name}"
            )
            result['step'] = i + 1
            result['added_group'] = group_name
            result['cumulative_groups'] = group_order[:i+1]
            
            if i > 0:
                result['incremental_gain'] = result['auc_roc'] - results[-1]['auc_roc']
            else:
                result['incremental_gain'] = result['auc_roc'] - 0.5  # vs random
            
            results.append(result)
        
        return pd.DataFrame(results)
    
    def run_behavioral_vs_traditional(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, Any]:
        """
        Compare behavioral data vs traditional clinical data.
        
        Key comparison for the paper: Does behavioral data improve prediction?
        
        Args:
            X: Features
            y: Targets
            
        Returns:
            Dictionary with comparison results
        """
        # Traditional features only
        traditional_groups = FeatureGroupDefinition.get_traditional_groups()
        traditional_features = []
        for features in traditional_groups.values():
            traditional_features.extend([f for f in features if f in self.feature_to_idx])
        traditional_indices = self._get_feature_indices(traditional_features)
        
        # Behavioral features only
        behavioral_groups = FeatureGroupDefinition.get_behavioral_groups()
        behavioral_features = []
        for features in behavioral_groups.values():
            behavioral_features.extend([f for f in features if f in self.feature_to_idx])
        behavioral_indices = self._get_feature_indices(behavioral_features)
        
        # Combined
        combined_indices = list(set(traditional_indices + behavioral_indices))
        
        # Evaluate each
        results = {
            'traditional_only': self._evaluate_features(
                X, y, traditional_indices, "Traditional Only"
            ),
            'behavioral_only': self._evaluate_features(
                X, y, behavioral_indices, "Behavioral Only"
            ),
            'combined': self._evaluate_features(
                X, y, combined_indices, "Combined"
            )
        }
        
        # Calculate improvement
        if results['traditional_only']['auc_roc'] and results['combined']['auc_roc']:
            results['behavioral_improvement'] = {
                'auc_gain': results['combined']['auc_roc'] - results['traditional_only']['auc_roc'],
                'relative_gain': (results['combined']['auc_roc'] - results['traditional_only']['auc_roc']) / 
                                results['traditional_only']['auc_roc'] * 100,
                'brier_improvement': results['traditional_only']['brier_score'] - results['combined']['brier_score']
            }
        
        return results
    
    def run_single_feature_importance(
        self,
        X: np.ndarray,
        y: np.ndarray,
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        Evaluate importance of individual features via leave-one-out.
        
        Args:
            X: Features
            y: Targets
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        # Get baseline
        all_indices = list(range(X.shape[1]))
        baseline = self._evaluate_features(X, y, all_indices, "Baseline")
        baseline_auc = baseline['auc_roc']
        
        results = []
        
        for i, feature_name in enumerate(self.feature_names):
            # Leave out this feature
            indices = [j for j in all_indices if j != i]
            result = self._evaluate_features(X, y, indices, f"Without {feature_name}")
            
            importance = baseline_auc - result['auc_roc']
            
            results.append({
                'feature': feature_name,
                'auc_without': result['auc_roc'],
                'importance': importance,
                'relative_importance': importance / baseline_auc * 100 if baseline_auc > 0 else 0
            })
        
        df = pd.DataFrame(results).sort_values('importance', ascending=False)
        df['rank'] = range(1, len(df) + 1)
        
        return df.head(top_n) if top_n else df
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of ablation study results."""
        if not self.results:
            return {}
        
        df = pd.DataFrame(self.results)
        
        # Full model performance
        full_model = df[df['ablation_type'] == 'baseline'].iloc[0]
        
        # Most important groups (by leave-one-out contribution)
        loo = df[df['ablation_type'] == 'leave_one_out'].copy()
        if 'contribution' in loo.columns:
            loo = loo.sort_values('contribution', ascending=False)
            top_groups = loo[['group', 'contribution']].head(5).to_dict('records')
        else:
            top_groups = []
        
        return {
            'full_model_auc': full_model['auc_roc'],
            'full_model_brier': full_model['brier_score'],
            'n_feature_groups': len(self.available_groups),
            'top_contributing_groups': top_groups
        }


class ComponentAblation:
    """
    Ablation study for model components (e.g., attention, regularization).
    """
    
    def __init__(
        self,
        base_model_class: Any,
        base_params: Dict[str, Any],
        cv: int = 5,
        random_state: int = 42
    ):
        """
        Initialize component ablation.
        
        Args:
            base_model_class: Base model class
            base_params: Base model parameters
            cv: Cross-validation folds
            random_state: Random seed
        """
        self.base_model_class = base_model_class
        self.base_params = base_params
        self.cv = cv
        self.random_state = random_state
    
    def ablate_component(
        self,
        X: np.ndarray,
        y: np.ndarray,
        component_name: str,
        component_value: Any,
        ablated_value: Any
    ) -> Dict[str, Any]:
        """
        Evaluate impact of removing/changing a component.
        
        Args:
            X: Features
            y: Targets
            component_name: Name of component parameter
            component_value: Original value
            ablated_value: Value when ablated
            
        Returns:
            Dictionary with ablation results
        """
        cv = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        
        # With component
        params_with = {**self.base_params, component_name: component_value}
        model_with = self.base_model_class(**params_with)
        
        # Without component
        params_without = {**self.base_params, component_name: ablated_value}
        model_without = self.base_model_class(**params_without)
        
        aucs_with = []
        aucs_without = []
        
        for train_idx, val_idx in cv.split(X, y):
            # With component
            model_with_clone = clone(model_with)
            model_with_clone.fit(X[train_idx], y[train_idx])
            y_prob = model_with_clone.predict_proba(X[val_idx])[:, 1]
            aucs_with.append(roc_auc_score(y[val_idx], y_prob))
            
            # Without component
            model_without_clone = clone(model_without)
            model_without_clone.fit(X[train_idx], y[train_idx])
            y_prob = model_without_clone.predict_proba(X[val_idx])[:, 1]
            aucs_without.append(roc_auc_score(y[val_idx], y_prob))
        
        return {
            'component': component_name,
            'with_value': component_value,
            'without_value': ablated_value,
            'auc_with': np.mean(aucs_with),
            'auc_without': np.mean(aucs_without),
            'contribution': np.mean(aucs_with) - np.mean(aucs_without)
        }


def run_ablation_study(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    output_path: str = None
) -> Dict[str, pd.DataFrame]:
    """
    Convenience function to run complete ablation study.
    
    Args:
        model: Model to evaluate
        X: Features
        y: Targets
        feature_names: Feature names
        output_path: Optional path to save results
        
    Returns:
        Dictionary with all ablation results
    """
    study = AblationStudy(model, feature_names)
    
    results = {
        'full_ablation': study.run_full_ablation(X, y),
        'incremental': study.run_incremental_ablation(X, y),
        'behavioral_vs_traditional': study.run_behavioral_vs_traditional(X, y),
        'summary': study.get_summary()
    }
    
    if output_path:
        results['full_ablation'].to_csv(f"{output_path}_full.csv", index=False)
        results['incremental'].to_csv(f"{output_path}_incremental.csv", index=False)
        logger.info(f"Results saved to {output_path}")
    
    return results
