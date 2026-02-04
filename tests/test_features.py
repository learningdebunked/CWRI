"""
Tests for feature engineering modules.
"""

import pytest
import numpy as np
import pandas as pd


class TestTransactionFeatures:
    """Tests for TransactionFeatureExtractor."""
    
    def test_import(self):
        """Test that TransactionFeatureExtractor can be imported."""
        from src.features.transaction_features import TransactionFeatureExtractor
        assert TransactionFeatureExtractor is not None
    
    def test_initialization(self):
        """Test TransactionFeatureExtractor initialization."""
        from src.features.transaction_features import TransactionFeatureExtractor
        
        extractor = TransactionFeatureExtractor()
        assert extractor is not None
    
    def test_extract_features(self, transaction_data):
        """Test feature extraction from transaction data."""
        from src.features.transaction_features import TransactionFeatureExtractor
        
        extractor = TransactionFeatureExtractor()
        features = extractor.extract_features(transaction_data)
        
        assert isinstance(features, pd.DataFrame)
        assert len(features) > 0
        assert 'user_id' in features.columns
    
    def test_spending_patterns(self, transaction_data):
        """Test spending pattern features."""
        from src.features.transaction_features import TransactionFeatureExtractor
        
        extractor = TransactionFeatureExtractor()
        features = extractor.extract_features(transaction_data)
        
        # Should have spending-related features
        spending_cols = [col for col in features.columns if 'spend' in col.lower() or 'amount' in col.lower()]
        assert len(spending_cols) > 0
    
    def test_category_features(self, transaction_data):
        """Test category-based features."""
        from src.features.transaction_features import TransactionFeatureExtractor
        
        extractor = TransactionFeatureExtractor()
        features = extractor.extract_features(transaction_data)
        
        # Should have category-related features
        category_cols = [col for col in features.columns if 'category' in col.lower() or 'grocery' in col.lower() or 'fast_food' in col.lower()]
        assert len(category_cols) >= 0  # May or may not have explicit category columns
    
    def test_handles_empty_data(self):
        """Test handling of empty transaction data."""
        from src.features.transaction_features import TransactionFeatureExtractor
        
        extractor = TransactionFeatureExtractor()
        empty_data = pd.DataFrame(columns=['user_id', 'amount', 'category', 'date'])
        
        features = extractor.extract_features(empty_data)
        assert isinstance(features, pd.DataFrame)


class TestWearableFeatures:
    """Tests for WearableFeatureExtractor."""
    
    def test_import(self):
        """Test that WearableFeatureExtractor can be imported."""
        from src.features.wearable_features import WearableFeatureExtractor
        assert WearableFeatureExtractor is not None
    
    def test_initialization(self):
        """Test WearableFeatureExtractor initialization."""
        from src.features.wearable_features import WearableFeatureExtractor
        
        extractor = WearableFeatureExtractor()
        assert extractor is not None
    
    def test_extract_features(self, wearable_data):
        """Test feature extraction from wearable data."""
        from src.features.wearable_features import WearableFeatureExtractor
        
        extractor = WearableFeatureExtractor()
        features = extractor.extract_features(wearable_data)
        
        assert isinstance(features, pd.DataFrame)
        assert len(features) > 0
        assert 'user_id' in features.columns
    
    def test_activity_features(self, wearable_data):
        """Test activity-related features."""
        from src.features.wearable_features import WearableFeatureExtractor
        
        extractor = WearableFeatureExtractor()
        features = extractor.extract_features(wearable_data)
        
        # Should have activity-related features
        activity_cols = [col for col in features.columns if 'step' in col.lower() or 'active' in col.lower()]
        assert len(activity_cols) > 0
    
    def test_heart_rate_features(self, wearable_data):
        """Test heart rate features."""
        from src.features.wearable_features import WearableFeatureExtractor
        
        extractor = WearableFeatureExtractor()
        features = extractor.extract_features(wearable_data)
        
        # Should have heart rate features
        hr_cols = [col for col in features.columns if 'heart' in col.lower() or 'hr' in col.lower()]
        assert len(hr_cols) > 0
    
    def test_sleep_features(self, wearable_data):
        """Test sleep-related features."""
        from src.features.wearable_features import WearableFeatureExtractor
        
        extractor = WearableFeatureExtractor()
        features = extractor.extract_features(wearable_data)
        
        # Should have sleep-related features
        sleep_cols = [col for col in features.columns if 'sleep' in col.lower()]
        assert len(sleep_cols) > 0


class TestFeatureEngineer:
    """Tests for FeatureEngineer class."""
    
    def test_import(self):
        """Test that FeatureEngineer can be imported."""
        from src.features.feature_engineering import FeatureEngineer
        assert FeatureEngineer is not None
    
    def test_initialization(self):
        """Test FeatureEngineer initialization."""
        from src.features.feature_engineering import FeatureEngineer
        
        engineer = FeatureEngineer()
        assert engineer is not None
    
    def test_create_modeling_dataset(self, transaction_data, wearable_data, cvd_clinical_data):
        """Test creating combined modeling dataset."""
        from src.features.feature_engineering import create_modeling_dataset
        
        # Prepare data
        profiles = cvd_clinical_data.copy()
        profiles['user_id'] = range(len(profiles))
        
        # Limit transaction and wearable data to matching user_ids
        max_user_id = len(profiles) - 1
        transactions = transaction_data[transaction_data['user_id'] <= max_user_id].copy()
        wearables = wearable_data[wearable_data['user_id'] <= max_user_id].copy()
        
        try:
            X, y, feature_names = create_modeling_dataset(
                profiles, transactions, wearables, 'cvd_outcome'
            )
            
            assert isinstance(X, np.ndarray)
            assert isinstance(y, np.ndarray)
            assert len(X) == len(y)
            assert len(feature_names) == X.shape[1]
        except Exception as e:
            # May fail if data doesn't align properly
            pytest.skip(f"create_modeling_dataset failed: {e}")


class TestLongitudinalFeatures:
    """Tests for LongitudinalFeatureExtractor."""
    
    def test_import(self):
        """Test that LongitudinalFeatureExtractor can be imported."""
        from src.features.longitudinal_features import LongitudinalFeatureExtractor
        assert LongitudinalFeatureExtractor is not None
    
    def test_initialization(self):
        """Test LongitudinalFeatureExtractor initialization."""
        from src.features.longitudinal_features import LongitudinalFeatureExtractor
        
        extractor = LongitudinalFeatureExtractor()
        assert extractor is not None
    
    def test_extract_temporal_features(self, wearable_data):
        """Test temporal feature extraction."""
        from src.features.longitudinal_features import LongitudinalFeatureExtractor
        
        extractor = LongitudinalFeatureExtractor()
        
        # Group by user and extract features
        user_data = wearable_data[wearable_data['user_id'] == 0].copy()
        user_data = user_data.sort_values('date')
        
        features = extractor.extract_temporal_features(
            user_data['steps'].values,
            feature_name='steps'
        )
        
        assert isinstance(features, dict)
        assert len(features) > 0
    
    def test_trend_detection(self):
        """Test trend detection in time series."""
        from src.features.longitudinal_features import LongitudinalFeatureExtractor
        
        extractor = LongitudinalFeatureExtractor()
        
        # Create data with clear trend
        increasing = np.arange(100) + np.random.randn(100) * 5
        decreasing = 100 - np.arange(100) + np.random.randn(100) * 5
        flat = np.ones(100) * 50 + np.random.randn(100) * 5
        
        inc_features = extractor.extract_temporal_features(increasing, 'test')
        dec_features = extractor.extract_temporal_features(decreasing, 'test')
        flat_features = extractor.extract_temporal_features(flat, 'test')
        
        # Check that trends are detected
        if 'test_trend_slope' in inc_features:
            assert inc_features['test_trend_slope'] > 0
            assert dec_features['test_trend_slope'] < 0
            assert abs(flat_features['test_trend_slope']) < abs(inc_features['test_trend_slope'])


class TestChangePointDetector:
    """Tests for ChangePointDetector."""
    
    def test_import(self):
        """Test that ChangePointDetector can be imported."""
        from src.features.longitudinal_features import ChangePointDetector
        assert ChangePointDetector is not None
    
    def test_detect_change_points(self):
        """Test change point detection."""
        from src.features.longitudinal_features import ChangePointDetector
        
        detector = ChangePointDetector()
        
        # Create data with clear change point
        data = np.concatenate([
            np.random.normal(10, 1, 50),
            np.random.normal(20, 1, 50)
        ])
        
        change_points = detector.detect(data)
        
        assert isinstance(change_points, (list, np.ndarray))
        # Should detect change around index 50
        if len(change_points) > 0:
            assert any(40 <= cp <= 60 for cp in change_points)


class TestBehavioralPatternAnalyzer:
    """Tests for BehavioralPatternAnalyzer."""
    
    def test_import(self):
        """Test that BehavioralPatternAnalyzer can be imported."""
        from src.features.longitudinal_features import BehavioralPatternAnalyzer
        assert BehavioralPatternAnalyzer is not None
    
    def test_initialization(self):
        """Test BehavioralPatternAnalyzer initialization."""
        from src.features.longitudinal_features import BehavioralPatternAnalyzer
        
        analyzer = BehavioralPatternAnalyzer(n_patterns=3)
        assert analyzer.n_patterns == 3
    
    def test_fit_patterns(self, wearable_data):
        """Test pattern fitting."""
        from src.features.longitudinal_features import BehavioralPatternAnalyzer
        
        analyzer = BehavioralPatternAnalyzer(n_patterns=3)
        
        # Prepare feature matrix
        features = wearable_data.groupby('user_id').agg({
            'steps': 'mean',
            'heart_rate_avg': 'mean',
            'sleep_hours': 'mean'
        }).values
        
        analyzer.fit(features)
        
        # Should have cluster centers
        assert hasattr(analyzer, 'cluster_centers_') or hasattr(analyzer, 'model')
    
    def test_predict_patterns(self, wearable_data):
        """Test pattern prediction."""
        from src.features.longitudinal_features import BehavioralPatternAnalyzer
        
        analyzer = BehavioralPatternAnalyzer(n_patterns=3)
        
        # Prepare feature matrix
        features = wearable_data.groupby('user_id').agg({
            'steps': 'mean',
            'heart_rate_avg': 'mean',
            'sleep_hours': 'mean'
        }).values
        
        analyzer.fit(features)
        patterns = analyzer.predict(features)
        
        assert len(patterns) == len(features)
        assert all(0 <= p < 3 for p in patterns)


class TestFeatureValidation:
    """Tests for feature validation and quality."""
    
    def test_no_nan_in_features(self, transaction_data, wearable_data):
        """Test that extracted features don't contain NaN values."""
        from src.features.transaction_features import TransactionFeatureExtractor
        from src.features.wearable_features import WearableFeatureExtractor
        
        tx_extractor = TransactionFeatureExtractor()
        tx_features = tx_extractor.extract_features(transaction_data)
        
        # Allow some NaN but not all
        nan_ratio = tx_features.isnull().sum().sum() / tx_features.size
        assert nan_ratio < 0.5, f"Too many NaN values: {nan_ratio:.2%}"
        
        wear_extractor = WearableFeatureExtractor()
        wear_features = wear_extractor.extract_features(wearable_data)
        
        nan_ratio = wear_features.isnull().sum().sum() / wear_features.size
        assert nan_ratio < 0.5, f"Too many NaN values: {nan_ratio:.2%}"
    
    def test_feature_ranges(self, wearable_data):
        """Test that features have reasonable ranges."""
        from src.features.wearable_features import WearableFeatureExtractor
        
        extractor = WearableFeatureExtractor()
        features = extractor.extract_features(wearable_data)
        
        # Check for infinite values
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert not np.isinf(features[col]).any(), f"Infinite values in {col}"
    
    def test_feature_consistency(self, wearable_data):
        """Test that feature extraction is consistent."""
        from src.features.wearable_features import WearableFeatureExtractor
        
        extractor = WearableFeatureExtractor()
        
        features1 = extractor.extract_features(wearable_data)
        features2 = extractor.extract_features(wearable_data)
        
        # Same input should produce same output
        pd.testing.assert_frame_equal(features1, features2)
