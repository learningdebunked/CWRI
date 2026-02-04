"""
Data loading utilities for public cardiovascular datasets.
Supports Framingham, UCI Heart Disease, NHANES, and synthetic data.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import requests
from io import StringIO
import zipfile
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Load and manage cardiovascular risk datasets."""
    
    # UCI Heart Disease dataset URLs
    UCI_HEART_URLS = {
        'cleveland': 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data',
        'hungarian': 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data',
        'switzerland': 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.switzerland.data',
        'va': 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data'
    }
    
    UCI_HEART_COLUMNS = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    
    def __init__(self, data_dir: str = "data"):
        """Initialize DataLoader with data directory."""
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Create directories
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def load_uci_heart_disease(self, sources: List[str] = None) -> pd.DataFrame:
        """
        Load UCI Heart Disease dataset from multiple sources.
        
        Args:
            sources: List of sources to load ('cleveland', 'hungarian', etc.)
                    If None, loads all available sources.
        
        Returns:
            Combined DataFrame with heart disease data
        """
        if sources is None:
            sources = list(self.UCI_HEART_URLS.keys())
        
        dfs = []
        for source in sources:
            if source not in self.UCI_HEART_URLS:
                logger.warning(f"Unknown source: {source}")
                continue
            
            cache_path = self.raw_dir / f"uci_heart_{source}.csv"
            
            if cache_path.exists():
                logger.info(f"Loading cached {source} data")
                df = pd.read_csv(cache_path)
            else:
                logger.info(f"Downloading {source} data from UCI")
                try:
                    response = requests.get(self.UCI_HEART_URLS[source], timeout=30)
                    response.raise_for_status()
                    
                    df = pd.read_csv(
                        StringIO(response.text),
                        names=self.UCI_HEART_COLUMNS,
                        na_values='?'
                    )
                    df['source'] = source
                    df.to_csv(cache_path, index=False)
                except Exception as e:
                    logger.error(f"Failed to download {source}: {e}")
                    continue
            
            dfs.append(df)
        
        if not dfs:
            raise ValueError("No data loaded from any source")
        
        combined = pd.concat(dfs, ignore_index=True)
        
        # Convert target to binary (0 = no disease, 1 = disease)
        combined['target'] = (combined['target'] > 0).astype(int)
        
        logger.info(f"Loaded {len(combined)} records from {len(dfs)} sources")
        return combined
    
    def load_framingham(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """
        Load Framingham Heart Study dataset.
        
        Note: This dataset requires manual download from Kaggle.
        Place the file in data/raw/framingham.csv
        
        Args:
            filepath: Optional path to the Framingham CSV file
        
        Returns:
            DataFrame with Framingham data
        """
        if filepath is None:
            filepath = self.raw_dir / "framingham.csv"
        
        if not Path(filepath).exists():
            logger.warning(
                "Framingham dataset not found. Please download from Kaggle:\n"
                "https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset\n"
                f"Place the file at: {filepath}"
            )
            # Return synthetic Framingham-like data for demonstration
            return self._generate_framingham_like_data()
        
        df = pd.read_csv(filepath)
        logger.info(f"Loaded Framingham data: {len(df)} records")
        return df
    
    def _generate_framingham_like_data(self, n_samples: int = 4000) -> pd.DataFrame:
        """Generate synthetic Framingham-like data for demonstration."""
        np.random.seed(42)
        
        logger.info(f"Generating synthetic Framingham-like data: {n_samples} samples")
        
        data = {
            'male': np.random.binomial(1, 0.45, n_samples),
            'age': np.random.normal(50, 12, n_samples).clip(30, 80).astype(int),
            'education': np.random.choice([1, 2, 3, 4], n_samples, p=[0.3, 0.35, 0.25, 0.1]),
            'currentSmoker': np.random.binomial(1, 0.4, n_samples),
            'cigsPerDay': np.zeros(n_samples),
            'BPMeds': np.random.binomial(1, 0.1, n_samples),
            'prevalentStroke': np.random.binomial(1, 0.02, n_samples),
            'prevalentHyp': np.random.binomial(1, 0.3, n_samples),
            'diabetes': np.random.binomial(1, 0.08, n_samples),
            'totChol': np.random.normal(240, 45, n_samples).clip(100, 400),
            'sysBP': np.random.normal(130, 20, n_samples).clip(90, 200),
            'diaBP': np.random.normal(82, 12, n_samples).clip(50, 120),
            'BMI': np.random.normal(26, 4, n_samples).clip(15, 50),
            'heartRate': np.random.normal(75, 12, n_samples).clip(45, 120),
            'glucose': np.random.normal(85, 25, n_samples).clip(50, 300),
        }
        
        # Add cigarettes for smokers
        smoker_mask = data['currentSmoker'] == 1
        data['cigsPerDay'][smoker_mask] = np.random.poisson(15, smoker_mask.sum())
        
        df = pd.DataFrame(data)
        
        # Generate target based on risk factors
        risk_score = (
            0.05 * (df['age'] - 30) / 50 +
            0.1 * df['male'] +
            0.15 * df['currentSmoker'] +
            0.1 * df['prevalentHyp'] +
            0.2 * df['diabetes'] +
            0.05 * (df['totChol'] - 150) / 200 +
            0.1 * (df['sysBP'] - 100) / 100 +
            0.05 * (df['BMI'] - 20) / 20
        )
        
        # Add noise and convert to probability
        prob = 1 / (1 + np.exp(-3 * (risk_score - 0.3)))
        df['TenYearCHD'] = np.random.binomial(1, prob)
        
        return df
    
    def load_nhanes_subset(self) -> pd.DataFrame:
        """
        Load a subset of NHANES-like data.
        
        Note: Full NHANES data requires downloading from CDC.
        This generates synthetic NHANES-like data for demonstration.
        
        Returns:
            DataFrame with NHANES-like data
        """
        return self._generate_nhanes_like_data()
    
    def _generate_nhanes_like_data(self, n_samples: int = 5000) -> pd.DataFrame:
        """Generate synthetic NHANES-like data."""
        np.random.seed(42)
        
        logger.info(f"Generating synthetic NHANES-like data: {n_samples} samples")
        
        # Demographics
        age = np.random.normal(45, 18, n_samples).clip(18, 85).astype(int)
        gender = np.random.binomial(1, 0.52, n_samples)  # 1 = female
        
        # Physical measurements
        height = np.where(
            gender == 1,
            np.random.normal(162, 7, n_samples),
            np.random.normal(175, 8, n_samples)
        )
        weight = np.where(
            gender == 1,
            np.random.normal(72, 18, n_samples),
            np.random.normal(85, 18, n_samples)
        )
        bmi = weight / (height / 100) ** 2
        
        # Blood pressure
        systolic_bp = np.random.normal(120, 18, n_samples).clip(80, 200)
        diastolic_bp = np.random.normal(78, 12, n_samples).clip(50, 120)
        
        # Lab values
        total_cholesterol = np.random.normal(200, 40, n_samples).clip(100, 400)
        hdl_cholesterol = np.random.normal(55, 15, n_samples).clip(20, 100)
        ldl_cholesterol = total_cholesterol - hdl_cholesterol - 30
        triglycerides = np.random.lognormal(4.8, 0.5, n_samples).clip(50, 500)
        fasting_glucose = np.random.normal(100, 25, n_samples).clip(60, 300)
        hba1c = np.random.normal(5.5, 0.8, n_samples).clip(4, 12)
        
        # Lifestyle factors
        smoking_status = np.random.choice(
            ['never', 'former', 'current'],
            n_samples,
            p=[0.55, 0.25, 0.20]
        )
        alcohol_drinks_per_week = np.random.exponential(3, n_samples).clip(0, 30)
        physical_activity_minutes = np.random.exponential(100, n_samples).clip(0, 500)
        sleep_hours = np.random.normal(7, 1.2, n_samples).clip(3, 12)
        
        # Diet quality score (0-100)
        diet_quality = np.random.beta(5, 3, n_samples) * 100
        
        # Medical history
        has_hypertension = np.random.binomial(1, 0.3, n_samples)
        has_diabetes = np.random.binomial(1, 0.1, n_samples)
        has_high_cholesterol = np.random.binomial(1, 0.25, n_samples)
        family_history_cvd = np.random.binomial(1, 0.2, n_samples)
        
        df = pd.DataFrame({
            'age': age,
            'gender': gender,
            'height_cm': height,
            'weight_kg': weight,
            'bmi': bmi,
            'systolic_bp': systolic_bp,
            'diastolic_bp': diastolic_bp,
            'total_cholesterol': total_cholesterol,
            'hdl_cholesterol': hdl_cholesterol,
            'ldl_cholesterol': ldl_cholesterol,
            'triglycerides': triglycerides,
            'fasting_glucose': fasting_glucose,
            'hba1c': hba1c,
            'smoking_status': smoking_status,
            'alcohol_drinks_per_week': alcohol_drinks_per_week,
            'physical_activity_minutes': physical_activity_minutes,
            'sleep_hours': sleep_hours,
            'diet_quality_score': diet_quality,
            'has_hypertension': has_hypertension,
            'has_diabetes': has_diabetes,
            'has_high_cholesterol': has_high_cholesterol,
            'family_history_cvd': family_history_cvd
        })
        
        # Generate CVD outcome based on risk factors
        risk_score = (
            0.03 * (age - 18) / 67 +
            0.05 * (1 - gender) +  # Male risk
            0.1 * (smoking_status == 'current') +
            0.05 * (smoking_status == 'former') +
            0.15 * has_diabetes +
            0.1 * has_hypertension +
            0.05 * (bmi - 18) / 32 +
            0.05 * (systolic_bp - 90) / 110 +
            0.05 * (total_cholesterol - 100) / 300 +
            0.05 * family_history_cvd -
            0.03 * (physical_activity_minutes / 500) -
            0.02 * (diet_quality / 100)
        )
        
        prob = 1 / (1 + np.exp(-4 * (risk_score - 0.25)))
        df['cvd_outcome'] = np.random.binomial(1, prob)
        
        return df
    
    def load_combined_dataset(self) -> Tuple[pd.DataFrame, Dict]:
        """
        Load and combine all available datasets into a unified format.
        
        Returns:
            Tuple of (combined DataFrame, metadata dict)
        """
        datasets = {}
        
        # Load UCI Heart Disease
        try:
            datasets['uci'] = self.load_uci_heart_disease(['cleveland'])
        except Exception as e:
            logger.warning(f"Could not load UCI data: {e}")
        
        # Load Framingham
        try:
            datasets['framingham'] = self.load_framingham()
        except Exception as e:
            logger.warning(f"Could not load Framingham data: {e}")
        
        # Load NHANES-like
        try:
            datasets['nhanes'] = self.load_nhanes_subset()
        except Exception as e:
            logger.warning(f"Could not load NHANES data: {e}")
        
        metadata = {
            'datasets_loaded': list(datasets.keys()),
            'total_samples': sum(len(df) for df in datasets.values()),
            'sources': {name: len(df) for name, df in datasets.items()}
        }
        
        logger.info(f"Loaded {metadata['total_samples']} total samples from {len(datasets)} datasets")
        
        return datasets, metadata


if __name__ == "__main__":
    # Test data loading
    loader = DataLoader()
    
    print("\n=== Loading UCI Heart Disease Dataset ===")
    uci_df = loader.load_uci_heart_disease(['cleveland'])
    print(f"Shape: {uci_df.shape}")
    print(f"Columns: {list(uci_df.columns)}")
    print(f"Target distribution:\n{uci_df['target'].value_counts()}")
    
    print("\n=== Loading Framingham Dataset ===")
    fram_df = loader.load_framingham()
    print(f"Shape: {fram_df.shape}")
    print(f"Columns: {list(fram_df.columns)}")
    
    print("\n=== Loading NHANES-like Dataset ===")
    nhanes_df = loader.load_nhanes_subset()
    print(f"Shape: {nhanes_df.shape}")
    print(f"Columns: {list(nhanes_df.columns)}")
