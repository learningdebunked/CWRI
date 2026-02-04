"""
Combined feature engineering pipeline.
Merges transaction, wearable, and clinical features for CVD prediction.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
import logging

from .transaction_features import TransactionFeatureExtractor
from .wearable_features import WearableFeatureExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Combined feature engineering pipeline for CVD risk prediction."""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize feature engineer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.transaction_extractor = TransactionFeatureExtractor(
            aggregation_windows=self.config.get('aggregation_windows', [7, 30, 90])
        )
        self.wearable_extractor = WearableFeatureExtractor(
            aggregation_windows=self.config.get('aggregation_windows', [7, 30, 90])
        )
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.selected_features = None
        self._fitted = False
    
    def extract_all_features(
        self,
        profiles: pd.DataFrame,
        transactions: Optional[pd.DataFrame] = None,
        wearables: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Extract and combine all features from multiple data sources.
        
        Args:
            profiles: Participant profiles with clinical data
            transactions: Optional transaction data
            wearables: Optional wearable data
        
        Returns:
            Combined feature DataFrame
        """
        logger.info("Extracting features from all data sources")
        
        # Start with profile features
        features = profiles.copy()
        
        # Extract transaction features
        if transactions is not None and len(transactions) > 0:
            logger.info("Extracting transaction features")
            trans_features = self.transaction_extractor.extract_features(
                transactions,
                participant_ids=profiles['participant_id'].tolist()
            )
            features = features.merge(trans_features, on='participant_id', how='left')
        
        # Extract wearable features
        if wearables is not None and len(wearables) > 0:
            logger.info("Extracting wearable features")
            wear_features = self.wearable_extractor.extract_features(
                wearables,
                participant_ids=profiles['participant_id'].tolist()
            )
            features = features.merge(wear_features, on='participant_id', how='left')
        
        # Create interaction features
        features = self._create_interaction_features(features)
        
        # Create risk score features
        features = self._create_risk_scores(features)
        
        logger.info(f"Total features extracted: {len(features.columns)}")
        
        return features
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between different data sources."""
        df = df.copy()
        
        # Activity-Diet interaction
        if 'avg_daily_steps' in df.columns and 'avg_health_score' in df.columns:
            df['activity_diet_score'] = (
                df['avg_daily_steps'] / 10000 * 0.5 +
                (df['avg_health_score'] + 1) / 2 * 0.5
            )
        
        # Sleep-Stress interaction
        if 'avg_sleep_quality' in df.columns and 'avg_stress_score' in df.columns:
            df['sleep_stress_balance'] = (
                df['avg_sleep_quality'] / 100 -
                df['avg_stress_score'] / 100
            )
        
        # Lifestyle consistency score
        consistency_cols = [c for c in df.columns if 'consistency' in c.lower()]
        if consistency_cols:
            df['overall_lifestyle_consistency'] = df[consistency_cols].mean(axis=1)
        
        # Healthy behavior composite
        healthy_indicators = []
        
        if 'pct_steps_goal_met' in df.columns:
            healthy_indicators.append(df['pct_steps_goal_met'])
        if 'pct_optimal_sleep' in df.columns:
            healthy_indicators.append(df['pct_optimal_sleep'])
        if 'pct_healthy_spending' in df.columns:
            healthy_indicators.append(df['pct_healthy_spending'])
        if 'pct_low_stress_days' in df.columns:
            healthy_indicators.append(df['pct_low_stress_days'])
        
        if healthy_indicators:
            df['healthy_behavior_composite'] = np.mean(healthy_indicators, axis=0)
        
        # Age-adjusted risk factors
        if 'age' in df.columns:
            age_factor = (df['age'] - 30) / 50  # Normalize age
            
            if 'systolic_bp' in df.columns:
                df['age_adjusted_bp'] = df['systolic_bp'] * (1 + 0.1 * age_factor)
            
            if 'total_cholesterol' in df.columns:
                df['age_adjusted_chol'] = df['total_cholesterol'] * (1 + 0.1 * age_factor)
        
        return df
    
    def _create_risk_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create composite risk scores."""
        df = df.copy()
        
        # Framingham-like risk score (simplified)
        risk_components = []
        
        if 'age' in df.columns:
            risk_components.append(('age', (df['age'] - 30) / 50, 0.15))
        if 'gender' in df.columns:
            risk_components.append(('gender', df['gender'], 0.1))
        if 'smoker' in df.columns:
            risk_components.append(('smoker', df['smoker'], 0.15))
        if 'systolic_bp' in df.columns:
            risk_components.append(('bp', (df['systolic_bp'] - 90) / 110, 0.15))
        if 'total_cholesterol' in df.columns:
            risk_components.append(('chol', (df['total_cholesterol'] - 120) / 180, 0.1))
        if 'bmi' in df.columns:
            risk_components.append(('bmi', (df['bmi'] - 18) / 22, 0.1))
        
        if risk_components:
            df['clinical_risk_score'] = sum(
                weight * values.clip(0, 1)
                for _, values, weight in risk_components
            )
        
        # Behavioral risk score
        behavior_components = []
        
        if 'pct_unhealthy_spending' in df.columns:
            behavior_components.append(df['pct_unhealthy_spending'])
        if 'pct_steps_goal_met' in df.columns:
            behavior_components.append(1 - df['pct_steps_goal_met'])
        if 'pct_optimal_sleep' in df.columns:
            behavior_components.append(1 - df['pct_optimal_sleep'])
        if 'avg_stress_score' in df.columns:
            behavior_components.append(df['avg_stress_score'] / 100)
        
        if behavior_components:
            df['behavioral_risk_score'] = np.mean(behavior_components, axis=0)
        
        # Combined risk score
        if 'clinical_risk_score' in df.columns and 'behavioral_risk_score' in df.columns:
            df['combined_risk_score'] = (
                0.6 * df['clinical_risk_score'] +
                0.4 * df['behavioral_risk_score']
            )
        
        return df
    
    def prepare_for_modeling(
        self,
        features: pd.DataFrame,
        target_col: str = 'cvd_outcome',
        exclude_cols: List[str] = None
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare features for model training.
        
        Args:
            features: Feature DataFrame
            target_col: Target column name
            exclude_cols: Columns to exclude from features
        
        Returns:
            Tuple of (X array, y array, feature names)
        """
        exclude_cols = exclude_cols or ['participant_id', 'source']
        exclude_cols.append(target_col)
        
        # Get target
        y = features[target_col].values if target_col in features.columns else None
        
        # Select feature columns
        feature_cols = [
            c for c in features.columns
            if c not in exclude_cols
            and features[c].dtype in ['int64', 'float64']
        ]
        
        X = features[feature_cols].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Handle infinite values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        logger.info(f"Prepared {X.shape[1]} features for modeling")
        
        return X.values, y, feature_cols
    
    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_features: Optional[int] = None
    ) -> np.ndarray:
        """
        Fit scaler and optional feature selector, then transform.
        
        Args:
            X: Feature array
            y: Target array
            n_features: Number of features to select (None = all)
        
        Returns:
            Transformed feature array
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Optional feature selection
        if n_features is not None and n_features < X.shape[1]:
            self.feature_selector = SelectKBest(
                score_func=mutual_info_classif,
                k=n_features
            )
            X_scaled = self.feature_selector.fit_transform(X_scaled, y)
            logger.info(f"Selected top {n_features} features")
        
        self._fitted = True
        return X_scaled
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform features using fitted scaler and selector."""
        if not self._fitted:
            raise ValueError("Must call fit_transform before transform")
        
        X_scaled = self.scaler.transform(X)
        
        if self.feature_selector is not None:
            X_scaled = self.feature_selector.transform(X_scaled)
        
        return X_scaled
    
    def get_feature_importance(
        self,
        feature_names: List[str]
    ) -> pd.DataFrame:
        """Get feature importance from selector."""
        if self.feature_selector is None:
            return pd.DataFrame()
        
        scores = self.feature_selector.scores_
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': scores
        }).sort_values('importance', ascending=False)
        
        return importance_df


def create_modeling_dataset(
    profiles: pd.DataFrame,
    transactions: pd.DataFrame,
    wearables: pd.DataFrame,
    target_col: str = 'cvd_outcome'
) -> Tuple[np.ndarray, np.ndarray, List[str], pd.DataFrame]:
    """
    Convenience function to create a complete modeling dataset.
    
    Args:
        profiles: Participant profiles
        transactions: Transaction data
        wearables: Wearable data
        target_col: Target column name
    
    Returns:
        Tuple of (X, y, feature_names, full_features_df)
    """
    engineer = FeatureEngineer()
    
    # Extract all features
    features = engineer.extract_all_features(profiles, transactions, wearables)
    
    # Prepare for modeling
    X, y, feature_names = engineer.prepare_for_modeling(features, target_col)
    
    return X, y, feature_names, features


if __name__ == "__main__":
    from src.data.synthetic_generator import SyntheticDataGenerator
    
    # Generate test data
    generator = SyntheticDataGenerator()
    dataset = generator.generate_complete_dataset(n_participants=500, days=180)
    
    # Create modeling dataset
    X, y, feature_names, features = create_modeling_dataset(
        dataset['profiles'],
        dataset['transactions'],
        dataset['wearables']
    )
    
    print("\n=== Modeling Dataset ===")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"Number of features: {len(feature_names)}")
    print(f"\nTarget distribution:")
    print(f"  Class 0: {(y == 0).sum()}")
    print(f"  Class 1: {(y == 1).sum()}")
    
    print(f"\nSample feature names:")
    for name in feature_names[:20]:
        print(f"  - {name}")
