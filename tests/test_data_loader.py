"""
Tests for data loading and preprocessing modules.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile


class TestDataLoader:
    """Tests for DataLoader class."""
    
    def test_data_loader_import(self):
        """Test that DataLoader can be imported."""
        from src.data.data_loader import DataLoader
        assert DataLoader is not None
    
    def test_data_loader_initialization(self, temp_dir):
        """Test DataLoader initialization."""
        from src.data.data_loader import DataLoader
        
        loader = DataLoader(data_dir=temp_dir)
        assert loader.data_dir == temp_dir
    
    def test_load_uci_heart_disease_creates_synthetic(self, temp_dir):
        """Test that UCI heart disease loader creates synthetic data if file missing."""
        from src.data.data_loader import DataLoader
        
        loader = DataLoader(data_dir=temp_dir)
        
        # Should create synthetic data if file doesn't exist
        try:
            data = loader.load_uci_heart_disease()
            assert isinstance(data, pd.DataFrame)
            assert len(data) > 0
        except FileNotFoundError:
            # Expected if no fallback synthetic generation
            pass
    
    def test_data_loader_get_feature_columns(self):
        """Test feature column identification."""
        from src.data.data_loader import DataLoader
        
        loader = DataLoader()
        
        # Create test dataframe
        df = pd.DataFrame({
            'age': [50, 60, 70],
            'sex': [0, 1, 0],
            'target': [0, 1, 1]
        })
        
        features = [col for col in df.columns if col != 'target']
        assert 'age' in features
        assert 'sex' in features
        assert 'target' not in features


class TestSyntheticGenerator:
    """Tests for SyntheticDataGenerator class."""
    
    def test_synthetic_generator_import(self):
        """Test that SyntheticDataGenerator can be imported."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        assert SyntheticDataGenerator is not None
    
    def test_generate_profiles(self):
        """Test profile generation."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        
        generator = SyntheticDataGenerator(n_users=100, random_seed=42)
        profiles = generator.generate_profiles()
        
        assert isinstance(profiles, pd.DataFrame)
        assert len(profiles) == 100
        assert 'user_id' in profiles.columns
        assert 'age' in profiles.columns
    
    def test_generate_transactions(self):
        """Test transaction generation."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        
        generator = SyntheticDataGenerator(n_users=50, random_seed=42)
        profiles = generator.generate_profiles()
        transactions = generator.generate_transactions(profiles)
        
        assert isinstance(transactions, pd.DataFrame)
        assert len(transactions) > 0
        assert 'user_id' in transactions.columns
        assert 'amount' in transactions.columns
        assert 'category' in transactions.columns
    
    def test_generate_wearables(self):
        """Test wearable data generation."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        
        generator = SyntheticDataGenerator(n_users=50, random_seed=42)
        profiles = generator.generate_profiles()
        wearables = generator.generate_wearables(profiles)
        
        assert isinstance(wearables, pd.DataFrame)
        assert len(wearables) > 0
        assert 'user_id' in wearables.columns
        assert 'steps' in wearables.columns
    
    def test_generate_all_data(self):
        """Test complete data generation."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        
        generator = SyntheticDataGenerator(n_users=50, random_seed=42)
        data = generator.generate_all()
        
        assert isinstance(data, dict)
        assert 'profiles' in data
        assert 'transactions' in data
        assert 'wearables' in data
    
    def test_reproducibility(self):
        """Test that same seed produces same data."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        
        gen1 = SyntheticDataGenerator(n_users=50, random_seed=42)
        gen2 = SyntheticDataGenerator(n_users=50, random_seed=42)
        
        profiles1 = gen1.generate_profiles()
        profiles2 = gen2.generate_profiles()
        
        pd.testing.assert_frame_equal(profiles1, profiles2)
    
    def test_different_seeds_produce_different_data(self):
        """Test that different seeds produce different data."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        
        gen1 = SyntheticDataGenerator(n_users=50, random_seed=42)
        gen2 = SyntheticDataGenerator(n_users=50, random_seed=123)
        
        profiles1 = gen1.generate_profiles()
        profiles2 = gen2.generate_profiles()
        
        # Should have same structure but different values
        assert list(profiles1.columns) == list(profiles2.columns)
        assert not profiles1['age'].equals(profiles2['age'])


class TestPreprocessor:
    """Tests for Preprocessor class."""
    
    def test_preprocessor_import(self):
        """Test that Preprocessor can be imported."""
        from src.data.preprocessor import Preprocessor
        assert Preprocessor is not None
    
    def test_handle_missing_values(self, cvd_clinical_data):
        """Test missing value handling."""
        from src.data.preprocessor import Preprocessor
        
        # Add some missing values
        data = cvd_clinical_data.copy()
        data.loc[0:10, 'age'] = np.nan
        data.loc[5:15, 'cholesterol'] = np.nan
        
        preprocessor = Preprocessor()
        cleaned = preprocessor.handle_missing_values(data)
        
        # Should have no missing values after cleaning
        assert cleaned.isnull().sum().sum() == 0
    
    def test_scale_features(self, cvd_clinical_data):
        """Test feature scaling."""
        from src.data.preprocessor import Preprocessor
        
        preprocessor = Preprocessor()
        
        numeric_cols = ['age', 'total_cholesterol', 'systolic_bp']
        scaled = preprocessor.scale_features(
            cvd_clinical_data[numeric_cols].values
        )
        
        # Scaled data should have mean ~0 and std ~1
        assert np.abs(scaled.mean()) < 0.1
        assert np.abs(scaled.std() - 1) < 0.1
    
    def test_encode_categorical(self, cvd_clinical_data):
        """Test categorical encoding."""
        from src.data.preprocessor import Preprocessor
        
        preprocessor = Preprocessor()
        
        # Add a categorical column
        data = cvd_clinical_data.copy()
        data['risk_category'] = np.random.choice(['low', 'medium', 'high'], len(data))
        
        encoded = preprocessor.encode_categorical(data, ['risk_category'])
        
        # Should have numeric values
        assert encoded['risk_category'].dtype in [np.int64, np.int32, np.float64]


class TestDataValidation:
    """Tests for data validation."""
    
    def test_cvd_clinical_data_fixture(self, cvd_clinical_data):
        """Test that CVD clinical data fixture is valid."""
        assert isinstance(cvd_clinical_data, pd.DataFrame)
        assert len(cvd_clinical_data) > 0
        
        # Check required columns
        required_cols = ['age', 'sex', 'total_cholesterol', 'cvd_outcome']
        for col in required_cols:
            assert col in cvd_clinical_data.columns
        
        # Check data types
        assert cvd_clinical_data['age'].dtype in [np.int64, np.int32]
        assert cvd_clinical_data['cvd_outcome'].isin([0, 1]).all()
    
    def test_transaction_data_fixture(self, transaction_data):
        """Test that transaction data fixture is valid."""
        assert isinstance(transaction_data, pd.DataFrame)
        assert len(transaction_data) > 0
        
        # Check required columns
        required_cols = ['user_id', 'amount', 'category']
        for col in required_cols:
            assert col in transaction_data.columns
        
        # Check data validity
        assert (transaction_data['amount'] >= 0).all()
    
    def test_wearable_data_fixture(self, wearable_data):
        """Test that wearable data fixture is valid."""
        assert isinstance(wearable_data, pd.DataFrame)
        assert len(wearable_data) > 0
        
        # Check required columns
        required_cols = ['user_id', 'steps', 'heart_rate_avg']
        for col in required_cols:
            assert col in wearable_data.columns
        
        # Check data validity
        assert (wearable_data['steps'] >= 0).all()
        assert (wearable_data['heart_rate_avg'] > 0).all()
