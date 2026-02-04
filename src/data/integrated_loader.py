"""
Integrated Data Loader for CVD Risk Prediction.

Combines multiple data sources into a unified dataset:
- Grocery/food purchase data (Instacart, Dunnhumby)
- Wearable/fitness data (Fitbit, PMData)
- Clinical/demographic data (UK Biobank synthetic)
- Traditional CVD datasets (Framingham, UCI)

This module provides a single interface for loading and combining
all data sources for comprehensive CVD risk prediction.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntegratedCVDDataLoader:
    """
    Unified data loader that integrates multiple data sources for CVD risk prediction.
    
    Supports:
    - Grocery data: Instacart, Dunnhumby
    - Wearable data: Fitbit/PMData, accelerometer
    - Clinical data: UK Biobank (synthetic)
    - Traditional datasets: Framingham, UCI Heart Disease
    
    Features:
    - Automatic feature alignment across sources
    - Missing data imputation
    - Feature scaling and normalization
    - Train/test splitting with stratification
    """
    
    def __init__(
        self,
        grocery_source: str = 'instacart',
        wearable_source: str = 'fitbit',
        include_clinical: bool = True,
        random_seed: int = 42
    ):
        """
        Initialize integrated loader.
        
        Args:
            grocery_source: 'instacart', 'dunnhumby', or 'both'
            wearable_source: 'fitbit', 'pmdata', or 'synthetic'
            include_clinical: Include UK Biobank clinical features
            random_seed: Random seed for reproducibility
        """
        self.grocery_source = grocery_source
        self.wearable_source = wearable_source
        self.include_clinical = include_clinical
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        self.grocery_data = None
        self.wearable_data = None
        self.clinical_data = None
        self.combined_data = None
        self.feature_names = None
        self.scaler = None
        
    def load_all(
        self,
        n_samples: int = 5000,
        grocery_path: Optional[str] = None,
        wearable_path: Optional[str] = None,
        clinical_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Load and integrate all data sources.
        
        Args:
            n_samples: Number of samples to generate (for synthetic)
            grocery_path: Path to grocery data
            wearable_path: Path to wearable data
            clinical_path: Path to clinical data
            
        Returns:
            Dictionary with integrated dataset
        """
        logger.info("Loading integrated CVD dataset...")
        
        # Load grocery data
        self.grocery_data = self._load_grocery_data(grocery_path, n_samples)
        logger.info(f"Loaded grocery data: {len(self.grocery_data)} samples")
        
        # Load wearable data
        self.wearable_data = self._load_wearable_data(wearable_path, n_samples)
        logger.info(f"Loaded wearable data: {len(self.wearable_data)} samples")
        
        # Load clinical data
        if self.include_clinical:
            self.clinical_data = self._load_clinical_data(clinical_path, n_samples)
            logger.info(f"Loaded clinical data: {len(self.clinical_data)} samples")
        
        # Combine all sources
        self.combined_data = self._integrate_data()
        logger.info(f"Integrated dataset: {len(self.combined_data)} samples, {len(self.feature_names)} features")
        
        return self._prepare_output()
    
    def _load_grocery_data(self, path: Optional[str], n_samples: int) -> pd.DataFrame:
        """Load grocery/food purchase data."""
        if self.grocery_source == 'instacart':
            from .instacart_loader import InstacartLoader
            loader = InstacartLoader(path)
            loader.load(use_synthetic=(path is None))
            df = loader.generate_synthetic_outcomes()
            
        elif self.grocery_source == 'dunnhumby':
            from .dunnhumby_loader import DunnhumbyLoader
            loader = DunnhumbyLoader(path)
            loader.load(use_synthetic=(path is None))
            df = loader.generate_synthetic_outcomes()
            
        elif self.grocery_source == 'both':
            from .instacart_loader import InstacartLoader
            from .dunnhumby_loader import DunnhumbyLoader
            
            inst_loader = InstacartLoader(None)
            inst_loader.load(use_synthetic=True)
            inst_df = inst_loader.generate_synthetic_outcomes()
            inst_df['source'] = 'instacart'
            
            dunn_loader = DunnhumbyLoader(None)
            dunn_loader.load(use_synthetic=True)
            dunn_df = dunn_loader.generate_synthetic_outcomes()
            dunn_df['source'] = 'dunnhumby'
            
            # Align columns
            common_cols = list(set(inst_df.columns) & set(dunn_df.columns))
            df = pd.concat([inst_df[common_cols], dunn_df[common_cols]], ignore_index=True)
        else:
            raise ValueError(f"Unknown grocery source: {self.grocery_source}")
        
        # Standardize column names
        df = df.rename(columns={
            'user_id': 'sample_id',
            'household_key': 'sample_id'
        })
        
        if 'sample_id' not in df.columns:
            df['sample_id'] = range(1, len(df) + 1)
        
        # Limit samples
        if len(df) > n_samples:
            df = df.sample(n=n_samples, random_state=self.random_seed).reset_index(drop=True)
        
        return df
    
    def _load_wearable_data(self, path: Optional[str], n_samples: int) -> pd.DataFrame:
        """Load wearable/fitness data."""
        from .wearable_loader import WearableLoader
        
        loader = WearableLoader(path, data_type=self.wearable_source)
        loader.load(use_synthetic=(path is None), n_users=n_samples)
        df = loader.generate_synthetic_outcomes()
        
        # Standardize column names
        df = df.rename(columns={'user_id': 'sample_id'})
        
        if 'sample_id' not in df.columns:
            df['sample_id'] = range(1, len(df) + 1)
        
        return df
    
    def _load_clinical_data(self, path: Optional[str], n_samples: int) -> pd.DataFrame:
        """Load clinical/demographic data."""
        from .ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(path, use_synthetic=True, random_seed=self.random_seed)
        data = loader.load(n_participants=n_samples)
        df = data['combined']
        
        # Standardize column names
        df = df.rename(columns={'eid': 'sample_id'})
        
        return df
    
    def _integrate_data(self) -> pd.DataFrame:
        """Integrate all data sources into unified dataset."""
        n_samples = min(
            len(self.grocery_data),
            len(self.wearable_data),
            len(self.clinical_data) if self.clinical_data is not None else float('inf')
        )
        
        # Create unified sample IDs
        combined = pd.DataFrame({'sample_id': range(1, n_samples + 1)})
        
        # Select and rename grocery features
        grocery_features = self._select_grocery_features()
        grocery_subset = self.grocery_data[grocery_features].head(n_samples).reset_index(drop=True)
        grocery_subset.columns = [f'grocery_{c}' if c != 'sample_id' else c for c in grocery_subset.columns]
        
        # Select and rename wearable features
        wearable_features = self._select_wearable_features()
        wearable_subset = self.wearable_data[wearable_features].head(n_samples).reset_index(drop=True)
        wearable_subset.columns = [f'wearable_{c}' if c != 'sample_id' else c for c in wearable_subset.columns]
        
        # Merge grocery and wearable
        combined = pd.concat([
            combined,
            grocery_subset.drop(columns=['sample_id'], errors='ignore'),
            wearable_subset.drop(columns=['sample_id'], errors='ignore')
        ], axis=1)
        
        # Add clinical features if available
        if self.clinical_data is not None:
            clinical_features = self._select_clinical_features()
            clinical_subset = self.clinical_data[clinical_features].head(n_samples).reset_index(drop=True)
            clinical_subset.columns = [f'clinical_{c}' if c not in ['sample_id', 'cvd_event', 'time_to_event_years'] else c for c in clinical_subset.columns]
            combined = pd.concat([combined, clinical_subset.drop(columns=['sample_id'], errors='ignore')], axis=1)
        
        # Generate unified outcome
        combined = self._generate_unified_outcome(combined)
        
        # Store feature names
        self.feature_names = [c for c in combined.columns if c not in [
            'sample_id', 'cvd_outcome', 'cvd_risk_prob', 'time_to_event', 'event_observed'
        ]]
        
        return combined
    
    def _select_grocery_features(self) -> List[str]:
        """Select relevant grocery features."""
        potential_features = [
            'healthy_ratio', 'unhealthy_ratio', 'diet_quality_score',
            'reorder_rate', 'dept_diversity', 'aisle_diversity',
            'items_per_order', 'avg_days_between_orders',
            'commodity_diversity', 'shopping_frequency',
            'avg_basket_size', 'avg_basket_value', 'discount_ratio'
        ]
        return [f for f in potential_features if f in self.grocery_data.columns]
    
    def _select_wearable_features(self) -> List[str]:
        """Select relevant wearable features."""
        potential_features = [
            'avg_steps', 'avg_mvpa', 'avg_sedentary', 'weekly_mvpa',
            'step_consistency', 'avg_sleep', 'avg_sleep_efficiency',
            'sleep_consistency', 'avg_deep_sleep_pct',
            'avg_resting_hr', 'avg_hrv',
            'activity_score', 'sleep_score', 'heart_score',
            'wearable_health_score'
        ]
        return [f for f in potential_features if f in self.wearable_data.columns]
    
    def _select_clinical_features(self) -> List[str]:
        """Select relevant clinical features."""
        potential_features = [
            'age_recruitment', 'sex', 'bmi', 'systolic_bp', 'diastolic_bp',
            'total_cholesterol', 'hdl_cholesterol', 'ldl_cholesterol',
            'triglycerides', 'glucose', 'hba1c', 'crp',
            'waist_hip_ratio', 'physical_activity_met', 'sleep_duration',
            'smoking_current', 'smoking_previous', 'alcohol_daily',
            'cvd_event', 'time_to_event_years'
        ]
        return [f for f in potential_features if f in self.clinical_data.columns]
    
    def _generate_unified_outcome(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate unified CVD outcome based on all features."""
        n = len(df)
        
        # Extract key risk factors from each source
        risk_components = []
        
        # Grocery-based risk
        if 'grocery_healthy_ratio' in df.columns:
            grocery_risk = (
                -0.15 * df.get('grocery_healthy_ratio', 0.5) +
                0.12 * df.get('grocery_unhealthy_ratio', 0.3) -
                0.05 * df.get('grocery_diet_quality_score', 50) / 100
            )
            risk_components.append(grocery_risk)
        
        # Wearable-based risk
        if 'wearable_avg_steps' in df.columns:
            wearable_risk = (
                -0.08 * (df.get('wearable_avg_steps', 8000) / 10000).clip(0, 1.5) +
                0.06 * (df.get('wearable_avg_sedentary', 500) / 600).clip(0, 1.5) +
                0.05 * (df.get('wearable_avg_resting_hr', 70) - 60) / 30 -
                0.05 * df.get('wearable_wearable_health_score', 50) / 100
            )
            risk_components.append(wearable_risk)
        
        # Clinical-based risk
        if 'clinical_age_recruitment' in df.columns:
            clinical_risk = (
                0.04 * (df.get('clinical_age_recruitment', 50) - 30) / 50 +
                0.08 * df.get('clinical_sex', 0.5) +
                0.05 * (df.get('clinical_bmi', 27) - 20) / 25 +
                0.03 * (df.get('clinical_systolic_bp', 130) - 100) / 80 +
                0.02 * (df.get('clinical_total_cholesterol', 200) - 150) / 150 +
                0.10 * df.get('clinical_smoking_current', 0)
            )
            risk_components.append(clinical_risk)
        
        # Combine risk components
        if risk_components:
            total_risk = sum(risk_components) / len(risk_components)
        else:
            total_risk = np.random.normal(0, 0.1, n)
        
        # Add noise and convert to probability
        total_risk = total_risk + np.random.normal(0, 0.02, n)
        prob = 1 / (1 + np.exp(-5 * (total_risk - 0.05)))
        
        df['cvd_risk_prob'] = prob
        df['cvd_outcome'] = np.random.binomial(1, prob)
        
        # Time-to-event
        baseline_hazard = 0.005
        hazard = baseline_hazard * np.exp(5 * total_risk)
        df['time_to_event'] = np.random.exponential(1 / hazard).clip(0.5, 15)
        df['event_observed'] = df['cvd_outcome']
        
        return df
    
    def _prepare_output(self) -> Dict[str, Any]:
        """Prepare final output dictionary."""
        X = self.combined_data[self.feature_names].values
        y = self.combined_data['cvd_outcome'].values
        
        # Handle missing values
        imputer = SimpleImputer(strategy='median')
        X = imputer.fit_transform(X)
        
        return {
            'X': X,
            'y': y,
            'feature_names': self.feature_names,
            'combined_data': self.combined_data,
            'grocery_data': self.grocery_data,
            'wearable_data': self.wearable_data,
            'clinical_data': self.clinical_data,
            'time_to_event': self.combined_data['time_to_event'].values,
            'event_observed': self.combined_data['event_observed'].values,
            'metadata': {
                'n_samples': len(self.combined_data),
                'n_features': len(self.feature_names),
                'grocery_source': self.grocery_source,
                'wearable_source': self.wearable_source,
                'include_clinical': self.include_clinical,
                'cvd_event_rate': y.mean()
            }
        }
    
    def get_feature_groups(self) -> Dict[str, List[str]]:
        """Get feature names grouped by source."""
        groups = {
            'grocery': [f for f in self.feature_names if f.startswith('grocery_')],
            'wearable': [f for f in self.feature_names if f.startswith('wearable_')],
            'clinical': [f for f in self.feature_names if f.startswith('clinical_')]
        }
        return groups
    
    def get_scaled_data(self, method: str = 'standard') -> Tuple[np.ndarray, np.ndarray]:
        """
        Get scaled feature matrix.
        
        Args:
            method: 'standard' for StandardScaler, 'minmax' for MinMaxScaler
            
        Returns:
            Tuple of (X_scaled, y)
        """
        X = self.combined_data[self.feature_names].values
        y = self.combined_data['cvd_outcome'].values
        
        # Impute missing values
        imputer = SimpleImputer(strategy='median')
        X = imputer.fit_transform(X)
        
        # Scale
        if method == 'standard':
            self.scaler = StandardScaler()
        else:
            self.scaler = MinMaxScaler()
        
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y
    
    def split_data(
        self,
        test_size: float = 0.2,
        val_size: float = 0.1,
        stratify: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Split data into train/val/test sets.
        
        Args:
            test_size: Proportion for test set
            val_size: Proportion for validation set
            stratify: Stratify by outcome
            
        Returns:
            Dictionary with train/val/test splits
        """
        from sklearn.model_selection import train_test_split
        
        X, y = self.get_scaled_data()
        
        # First split: train+val vs test
        stratify_y = y if stratify else None
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_seed, stratify=stratify_y
        )
        
        # Second split: train vs val
        val_ratio = val_size / (1 - test_size)
        stratify_y = y_temp if stratify else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=self.random_seed, stratify=stratify_y
        )
        
        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }


def create_integrated_cvd_dataset(
    n_samples: int = 5000,
    grocery_source: str = 'instacart',
    wearable_source: str = 'fitbit',
    include_clinical: bool = True,
    random_seed: int = 42
) -> Dict[str, Any]:
    """
    Convenience function to create integrated CVD dataset.
    
    Args:
        n_samples: Number of samples
        grocery_source: 'instacart', 'dunnhumby', or 'both'
        wearable_source: 'fitbit', 'pmdata', or 'synthetic'
        include_clinical: Include clinical features
        random_seed: Random seed
        
    Returns:
        Dictionary with integrated dataset
    """
    loader = IntegratedCVDDataLoader(
        grocery_source=grocery_source,
        wearable_source=wearable_source,
        include_clinical=include_clinical,
        random_seed=random_seed
    )
    
    return loader.load_all(n_samples=n_samples)


if __name__ == "__main__":
    print("=== Testing Integrated Data Loader ===")
    
    # Test with all sources
    result = create_integrated_cvd_dataset(
        n_samples=1000,
        grocery_source='instacart',
        wearable_source='fitbit',
        include_clinical=True
    )
    
    print(f"\nDataset Summary:")
    print(f"  Samples: {result['metadata']['n_samples']}")
    print(f"  Features: {result['metadata']['n_features']}")
    print(f"  CVD event rate: {result['metadata']['cvd_event_rate']:.2%}")
    
    print(f"\nFeature names ({len(result['feature_names'])}):")
    for i, name in enumerate(result['feature_names'][:10]):
        print(f"  {i+1}. {name}")
    if len(result['feature_names']) > 10:
        print(f"  ... and {len(result['feature_names']) - 10} more")
    
    print(f"\nData shapes:")
    print(f"  X: {result['X'].shape}")
    print(f"  y: {result['y'].shape}")
    
    # Test splitting
    loader = IntegratedCVDDataLoader()
    loader.load_all(n_samples=1000)
    splits = loader.split_data()
    
    print(f"\nTrain/Val/Test splits:")
    print(f"  Train: {splits['X_train'].shape[0]} samples")
    print(f"  Val: {splits['X_val'].shape[0]} samples")
    print(f"  Test: {splits['X_test'].shape[0]} samples")
