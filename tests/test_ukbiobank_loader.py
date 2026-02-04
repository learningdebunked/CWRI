"""
Tests for UK Biobank data loader module.
"""

import pytest
import numpy as np
import pandas as pd


class TestUKBiobankLoader:
    """Tests for UKBiobankLoader class."""
    
    def test_loader_initialization(self):
        """Test loader initialization."""
        from src.data.ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(use_synthetic=True, random_seed=42)
        
        assert loader.use_synthetic is True
        assert loader.random_seed == 42
    
    def test_load_synthetic_data(self):
        """Test loading synthetic UK Biobank-like data."""
        from src.data.ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(use_synthetic=True, random_seed=42)
        data = loader.load(
            n_participants=1000,
            include_food_purchase=True,
            include_wearables=True,
            follow_up_years=8.2
        )
        
        assert 'baseline' in data
        assert 'clinical' in data
        assert 'lifestyle' in data
        assert 'food_purchase' in data
        assert 'accelerometer' in data
        assert 'outcomes' in data
        assert 'combined' in data
        
        # Check baseline data
        assert len(data['baseline']) == 1000
        assert 'eid' in data['baseline'].columns
        assert 'age_recruitment' in data['baseline'].columns
        assert 'sex' in data['baseline'].columns
    
    def test_baseline_demographics(self):
        """Test baseline demographic data generation."""
        from src.data.ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(use_synthetic=True, random_seed=42)
        data = loader.load(n_participants=5000)
        
        baseline = data['baseline']
        
        # Age should be 40-69 (UK Biobank recruitment range)
        assert baseline['age_recruitment'].min() >= 40
        assert baseline['age_recruitment'].max() <= 69
        
        # Sex should be binary
        assert set(baseline['sex'].unique()).issubset({0, 1})
        
        # Ethnicity distribution
        assert 'ethnicity' in baseline.columns
    
    def test_clinical_measurements(self):
        """Test clinical measurement data generation."""
        from src.data.ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(use_synthetic=True, random_seed=42)
        data = loader.load(n_participants=1000)
        
        clinical = data['clinical']
        
        # Check required columns
        required_cols = [
            'bmi', 'systolic_bp', 'diastolic_bp',
            'total_cholesterol', 'hdl_cholesterol', 'glucose'
        ]
        for col in required_cols:
            assert col in clinical.columns
        
        # BMI should be in reasonable range
        assert clinical['bmi'].min() >= 15
        assert clinical['bmi'].max() <= 55
        
        # Blood pressure should be in reasonable range
        assert clinical['systolic_bp'].min() >= 80
        assert clinical['systolic_bp'].max() <= 220
    
    def test_food_purchase_data(self):
        """Test food purchase data generation."""
        from src.data.ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(use_synthetic=True, random_seed=42)
        data = loader.load(n_participants=500, include_food_purchase=True)
        
        food = data['food_purchase']
        
        # Check required columns
        assert 'healthy_food_ratio' in food.columns
        assert 'unhealthy_food_ratio' in food.columns
        assert 'monthly_food_spend' in food.columns
        
        # Ratios should be between 0 and 1
        assert food['healthy_food_ratio'].between(0, 1).all()
        
        # Spending should be positive
        assert (food['monthly_food_spend'] > 0).all()
    
    def test_accelerometer_data(self):
        """Test accelerometer/wearable data generation."""
        from src.data.ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(use_synthetic=True, random_seed=42)
        data = loader.load(n_participants=500, include_wearables=True)
        
        acc = data['accelerometer']
        
        # Check required columns
        assert 'daily_steps' in acc.columns
        assert 'mvpa_minutes' in acc.columns
        assert 'sleep_duration_acc' in acc.columns
        
        # Steps should be positive
        assert (acc['daily_steps'] > 0).all()
        
        # Sleep should be in reasonable range
        assert acc['sleep_duration_acc'].min() >= 3
        assert acc['sleep_duration_acc'].max() <= 12
    
    def test_outcomes_generation(self):
        """Test CVD outcomes generation."""
        from src.data.ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(use_synthetic=True, random_seed=42)
        data = loader.load(n_participants=5000, follow_up_years=10.0)
        
        outcomes = data['outcomes']
        
        # Check required columns
        assert 'cvd_event' in outcomes.columns
        assert 'time_to_event_years' in outcomes.columns
        assert 'cvd_type' in outcomes.columns
        
        # CVD event should be binary
        assert set(outcomes['cvd_event'].unique()).issubset({0, 1})
        
        # Time should be positive
        assert (outcomes['time_to_event_years'] > 0).all()
        
        # Event rate should be reasonable (5-15% over 10 years)
        event_rate = outcomes['cvd_event'].mean()
        assert 0.03 <= event_rate <= 0.20
    
    def test_get_feature_matrix(self):
        """Test feature matrix extraction."""
        from src.data.ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(use_synthetic=True, random_seed=42)
        loader.load(n_participants=1000)
        
        X, y, feature_names = loader.get_feature_matrix(
            include_food=True,
            include_accelerometer=True
        )
        
        assert X.shape[0] == 1000
        assert X.shape[1] == len(feature_names)
        assert len(y) == 1000
        
        # y should be binary
        assert set(np.unique(y)).issubset({0, 1})
        
        # X should not have NaN
        assert not np.isnan(X).any()
    
    def test_get_survival_data(self):
        """Test survival data extraction."""
        from src.data.ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(use_synthetic=True, random_seed=42)
        loader.load(n_participants=500)
        
        survival_df = loader.get_survival_data()
        
        assert 'eid' in survival_df.columns
        assert 'time' in survival_df.columns
        assert 'event' in survival_df.columns
        
        assert len(survival_df) == 500
    
    def test_get_summary_statistics(self):
        """Test summary statistics generation."""
        from src.data.ukbiobank_loader import UKBiobankLoader
        
        loader = UKBiobankLoader(use_synthetic=True, random_seed=42)
        loader.load(n_participants=1000)
        
        summary = loader.get_summary_statistics()
        
        assert isinstance(summary, pd.DataFrame)
        assert 'Variable' in summary.columns
        assert 'Mean' in summary.columns
        assert len(summary) > 0


class TestCreateUKBiobankLikeDataset:
    """Tests for convenience function."""
    
    def test_create_dataset(self):
        """Test dataset creation convenience function."""
        from src.data.ukbiobank_loader import create_ukbiobank_like_dataset
        
        result = create_ukbiobank_like_dataset(n_participants=500, random_seed=42)
        
        assert 'data' in result
        assert 'X' in result
        assert 'y' in result
        assert 'feature_names' in result
        assert 'metadata' in result
        assert 'summary' in result
        
        assert result['X'].shape[0] == 500
        assert len(result['y']) == 500


class TestUKBiobankFieldCodes:
    """Tests for field code definitions."""
    
    def test_field_codes_exist(self):
        """Test that field codes are defined."""
        from src.data.ukbiobank_loader import UKBiobankFieldCodes
        
        codes = UKBiobankFieldCodes()
        
        # Check some key field codes
        assert hasattr(codes, 'AGE_RECRUITMENT')
        assert hasattr(codes, 'SEX')
        assert hasattr(codes, 'BMI')
        assert hasattr(codes, 'SYSTOLIC_BP_AUTO')
        assert hasattr(codes, 'TOTAL_CHOLESTEROL')
        assert hasattr(codes, 'SMOKING_STATUS')
        assert hasattr(codes, 'CVD_OUTCOMES')
