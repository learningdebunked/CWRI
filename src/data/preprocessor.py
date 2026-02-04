"""
Data preprocessing utilities for CVD risk prediction.
Handles missing values, encoding, scaling, and feature transformation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess cardiovascular risk data for modeling."""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize preprocessor with optional configuration.
        
        Args:
            config: Configuration dictionary with preprocessing options
        """
        self.config = config or {}
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        self.feature_names = []
        self.categorical_columns = []
        self.numerical_columns = []
        self._fitted = False
    
    def fit(self, df: pd.DataFrame, target_col: str = None) -> 'DataPreprocessor':
        """
        Fit preprocessor on training data.
        
        Args:
            df: Training DataFrame
            target_col: Name of target column (excluded from preprocessing)
        
        Returns:
            Self for chaining
        """
        df_features = df.drop(columns=[target_col]) if target_col else df.copy()
        
        # Identify column types
        self.categorical_columns = df_features.select_dtypes(
            include=['object', 'category']
        ).columns.tolist()
        
        self.numerical_columns = df_features.select_dtypes(
            include=['int64', 'float64']
        ).columns.tolist()
        
        logger.info(f"Categorical columns: {self.categorical_columns}")
        logger.info(f"Numerical columns: {self.numerical_columns}")
        
        # Fit imputers
        if self.numerical_columns:
            self.imputers['numerical'] = SimpleImputer(strategy='median')
            self.imputers['numerical'].fit(df_features[self.numerical_columns])
        
        if self.categorical_columns:
            self.imputers['categorical'] = SimpleImputer(strategy='most_frequent')
            self.imputers['categorical'].fit(df_features[self.categorical_columns])
        
        # Fit scalers for numerical columns
        if self.numerical_columns:
            self.scalers['standard'] = StandardScaler()
            imputed_numerical = self.imputers['numerical'].transform(
                df_features[self.numerical_columns]
            )
            self.scalers['standard'].fit(imputed_numerical)
        
        # Fit encoders for categorical columns
        for col in self.categorical_columns:
            imputed_col = self.imputers['categorical'].transform(
                df_features[[col]]
            ).ravel()
            self.encoders[col] = LabelEncoder()
            self.encoders[col].fit(imputed_col)
        
        self._fitted = True
        logger.info("Preprocessor fitted successfully")
        
        return self
    
    def transform(self, df: pd.DataFrame, target_col: str = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Transform data using fitted preprocessor.
        
        Args:
            df: DataFrame to transform
            target_col: Name of target column
        
        Returns:
            Tuple of (features array, target array or None)
        """
        if not self._fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        # Separate target
        target = df[target_col].values if target_col else None
        df_features = df.drop(columns=[target_col]) if target_col else df.copy()
        
        transformed_parts = []
        self.feature_names = []
        
        # Transform numerical columns
        if self.numerical_columns:
            # Filter to only columns that exist
            existing_num_cols = [c for c in self.numerical_columns if c in df_features.columns]
            if existing_num_cols:
                imputed = self.imputers['numerical'].transform(df_features[existing_num_cols])
                scaled = self.scalers['standard'].transform(imputed)
                transformed_parts.append(scaled)
                self.feature_names.extend(existing_num_cols)
        
        # Transform categorical columns
        for col in self.categorical_columns:
            if col in df_features.columns:
                imputed = self.imputers['categorical'].transform(df_features[[col]]).ravel()
                # Handle unseen categories
                encoded = np.zeros(len(imputed))
                for i, val in enumerate(imputed):
                    try:
                        encoded[i] = self.encoders[col].transform([val])[0]
                    except ValueError:
                        encoded[i] = -1  # Unknown category
                transformed_parts.append(encoded.reshape(-1, 1))
                self.feature_names.append(col)
        
        if not transformed_parts:
            raise ValueError("No features to transform")
        
        X = np.hstack(transformed_parts)
        
        return X, target
    
    def fit_transform(self, df: pd.DataFrame, target_col: str = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fit and transform in one step."""
        self.fit(df, target_col)
        return self.transform(df, target_col)
    
    def prepare_train_test_split(
        self,
        df: pd.DataFrame,
        target_col: str,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare train/test split with preprocessing.
        
        Args:
            df: Full DataFrame
            target_col: Target column name
            test_size: Fraction for test set
            random_state: Random seed
        
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Split first to prevent data leakage
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state,
            stratify=df[target_col] if df[target_col].nunique() <= 10 else None
        )
        
        # Fit on training data only
        self.fit(train_df, target_col)
        
        # Transform both sets
        X_train, y_train = self.transform(train_df, target_col)
        X_test, y_test = self.transform(test_df, target_col)
        
        logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names after transformation."""
        return self.feature_names


class FraminghamPreprocessor(DataPreprocessor):
    """Specialized preprocessor for Framingham dataset."""
    
    FRAMINGHAM_FEATURES = [
        'male', 'age', 'education', 'currentSmoker', 'cigsPerDay',
        'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
        'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose'
    ]
    
    def preprocess_framingham(
        self,
        df: pd.DataFrame,
        target_col: str = 'TenYearCHD'
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Preprocess Framingham dataset with domain-specific handling.
        
        Args:
            df: Raw Framingham DataFrame
            target_col: Target column name
        
        Returns:
            Tuple of (processed features DataFrame, target Series)
        """
        df = df.copy()
        
        # Select relevant features
        available_features = [f for f in self.FRAMINGHAM_FEATURES if f in df.columns]
        
        # Handle missing values with domain knowledge
        if 'cigsPerDay' in df.columns:
            # Non-smokers should have 0 cigarettes
            df.loc[df['currentSmoker'] == 0, 'cigsPerDay'] = 0
            df['cigsPerDay'] = df['cigsPerDay'].fillna(0)
        
        if 'glucose' in df.columns:
            # Impute glucose with median
            df['glucose'] = df['glucose'].fillna(df['glucose'].median())
        
        if 'education' in df.columns:
            df['education'] = df['education'].fillna(df['education'].mode()[0])
        
        if 'BPMeds' in df.columns:
            df['BPMeds'] = df['BPMeds'].fillna(0)
        
        # Create derived features
        if 'sysBP' in df.columns and 'diaBP' in df.columns:
            df['pulse_pressure'] = df['sysBP'] - df['diaBP']
            df['mean_arterial_pressure'] = df['diaBP'] + (df['pulse_pressure'] / 3)
            available_features.extend(['pulse_pressure', 'mean_arterial_pressure'])
        
        if 'totChol' in df.columns and 'BMI' in df.columns:
            df['chol_bmi_ratio'] = df['totChol'] / df['BMI']
            available_features.append('chol_bmi_ratio')
        
        # Age risk categories
        if 'age' in df.columns:
            df['age_risk'] = pd.cut(
                df['age'],
                bins=[0, 40, 50, 60, 100],
                labels=[0, 1, 2, 3]
            ).astype(int)
            available_features.append('age_risk')
        
        X = df[available_features]
        y = df[target_col] if target_col in df.columns else None
        
        return X, y


class NHANESPreprocessor(DataPreprocessor):
    """Specialized preprocessor for NHANES-like data."""
    
    def preprocess_nhanes(
        self,
        df: pd.DataFrame,
        target_col: str = 'cvd_outcome'
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Preprocess NHANES-like dataset.
        
        Args:
            df: Raw NHANES DataFrame
            target_col: Target column name
        
        Returns:
            Tuple of (processed features DataFrame, target Series)
        """
        df = df.copy()
        
        # Encode smoking status
        if 'smoking_status' in df.columns:
            smoking_map = {'never': 0, 'former': 1, 'current': 2}
            df['smoking_encoded'] = df['smoking_status'].map(smoking_map)
        
        # Create metabolic syndrome indicator
        metabolic_conditions = []
        if 'bmi' in df.columns:
            metabolic_conditions.append(df['bmi'] >= 30)
        if 'systolic_bp' in df.columns:
            metabolic_conditions.append(df['systolic_bp'] >= 130)
        if 'fasting_glucose' in df.columns:
            metabolic_conditions.append(df['fasting_glucose'] >= 100)
        if 'triglycerides' in df.columns:
            metabolic_conditions.append(df['triglycerides'] >= 150)
        if 'hdl_cholesterol' in df.columns:
            metabolic_conditions.append(df['hdl_cholesterol'] < 40)
        
        if metabolic_conditions:
            df['metabolic_syndrome_score'] = sum(
                cond.astype(int) for cond in metabolic_conditions
            )
            df['has_metabolic_syndrome'] = (df['metabolic_syndrome_score'] >= 3).astype(int)
        
        # Physical activity categories
        if 'physical_activity_minutes' in df.columns:
            df['activity_level'] = pd.cut(
                df['physical_activity_minutes'],
                bins=[0, 75, 150, 300, float('inf')],
                labels=[0, 1, 2, 3]
            ).astype(int)
        
        # Sleep quality indicator
        if 'sleep_hours' in df.columns:
            df['optimal_sleep'] = ((df['sleep_hours'] >= 7) & (df['sleep_hours'] <= 9)).astype(int)
        
        # Select numerical features
        feature_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        feature_cols = [c for c in feature_cols if c != target_col]
        
        X = df[feature_cols]
        y = df[target_col] if target_col in df.columns else None
        
        return X, y


if __name__ == "__main__":
    from data_loader import DataLoader
    
    # Test with Framingham data
    loader = DataLoader()
    fram_df = loader.load_framingham()
    
    print("\n=== Testing Framingham Preprocessor ===")
    preprocessor = FraminghamPreprocessor()
    X, y = preprocessor.preprocess_framingham(fram_df)
    print(f"Features shape: {X.shape}")
    print(f"Feature columns: {list(X.columns)}")
    print(f"Target distribution:\n{y.value_counts()}")
    
    # Test train/test split
    print("\n=== Testing Train/Test Split ===")
    base_preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = base_preprocessor.prepare_train_test_split(
        fram_df, target_col='TenYearCHD'
    )
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}, y_test: {y_test.shape}")
