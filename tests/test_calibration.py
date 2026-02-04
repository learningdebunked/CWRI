"""
Tests for calibration assessment module.
"""

import pytest
import numpy as np
import pandas as pd


class TestCalibrationMetrics:
    """Tests for CalibrationMetrics class."""
    
    @pytest.fixture
    def sample_predictions(self):
        """Generate sample predictions for testing."""
        np.random.seed(42)
        n = 1000
        y_true = np.random.binomial(1, 0.2, n)
        # Well-calibrated predictions
        y_prob = np.random.beta(2, 8, n)
        y_prob[y_true == 1] = np.random.beta(5, 3, y_true.sum())
        y_prob = np.clip(y_prob, 0.01, 0.99)
        return y_true, y_prob
    
    def test_hosmer_lemeshow_test(self, sample_predictions):
        """Test Hosmer-Lemeshow goodness-of-fit test."""
        from src.evaluation.calibration import CalibrationMetrics
        
        y_true, y_prob = sample_predictions
        metrics = CalibrationMetrics(n_bins=10)
        
        result = metrics.hosmer_lemeshow_test(y_true, y_prob)
        
        assert 'statistic' in result
        assert 'p_value' in result
        assert 'degrees_of_freedom' in result
        assert 'is_calibrated' in result
        assert 'group_statistics' in result
        
        # P-value should be between 0 and 1
        assert 0 <= result['p_value'] <= 1
        
        # Statistic should be non-negative
        assert result['statistic'] >= 0
    
    def test_expected_calibration_error(self, sample_predictions):
        """Test Expected Calibration Error calculation."""
        from src.evaluation.calibration import CalibrationMetrics
        
        y_true, y_prob = sample_predictions
        metrics = CalibrationMetrics(n_bins=10)
        
        result = metrics.expected_calibration_error(y_true, y_prob)
        
        assert 'ece' in result
        assert 'mce' in result
        assert 'bin_statistics' in result
        
        # ECE should be between 0 and 1
        assert 0 <= result['ece'] <= 1
        
        # MCE should be >= ECE
        assert result['mce'] >= result['ece']
    
    def test_calibration_slope_intercept(self, sample_predictions):
        """Test calibration slope and intercept calculation."""
        from src.evaluation.calibration import CalibrationMetrics
        
        y_true, y_prob = sample_predictions
        metrics = CalibrationMetrics()
        
        result = metrics.calibration_slope_intercept(y_true, y_prob)
        
        assert 'calibration_slope' in result
        assert 'calibration_intercept' in result
        assert 'calibration_in_large' in result
        assert 'is_well_calibrated' in result
        
        # Slope should be positive for reasonable predictions
        assert result['calibration_slope'] > 0
    
    def test_spiegelhalter_z_test(self, sample_predictions):
        """Test Spiegelhalter's z-test."""
        from src.evaluation.calibration import CalibrationMetrics
        
        y_true, y_prob = sample_predictions
        metrics = CalibrationMetrics()
        
        result = metrics.spiegelhalter_z_test(y_true, y_prob)
        
        assert 'z_statistic' in result
        assert 'p_value' in result
        assert 'is_calibrated' in result
        
        # P-value should be between 0 and 1
        assert 0 <= result['p_value'] <= 1
    
    def test_brier_score_decomposition(self, sample_predictions):
        """Test Brier score decomposition."""
        from src.evaluation.calibration import CalibrationMetrics
        
        y_true, y_prob = sample_predictions
        metrics = CalibrationMetrics()
        
        result = metrics.brier_score_decomposition(y_true, y_prob)
        
        assert 'brier_score' in result
        assert 'reliability' in result
        assert 'resolution' in result
        assert 'uncertainty' in result
        
        # Brier score should be between 0 and 1
        assert 0 <= result['brier_score'] <= 1
        
        # Components should be non-negative
        assert result['reliability'] >= 0
        assert result['resolution'] >= 0
        assert result['uncertainty'] >= 0
    
    def test_calibration_curve_data(self, sample_predictions):
        """Test calibration curve data generation."""
        from src.evaluation.calibration import CalibrationMetrics
        
        y_true, y_prob = sample_predictions
        metrics = CalibrationMetrics(n_bins=10)
        
        curve_data = metrics.get_calibration_curve_data(y_true, y_prob)
        
        assert isinstance(curve_data, pd.DataFrame)
        assert 'mean_predicted' in curve_data.columns
        assert 'observed_frequency' in curve_data.columns
        assert 'ci_lower' in curve_data.columns
        assert 'ci_upper' in curve_data.columns
        
        # Values should be in [0, 1]
        assert curve_data['mean_predicted'].between(0, 1).all()
        assert curve_data['observed_frequency'].between(0, 1).all()
    
    def test_comprehensive_report(self, sample_predictions):
        """Test comprehensive calibration report."""
        from src.evaluation.calibration import CalibrationMetrics
        
        y_true, y_prob = sample_predictions
        metrics = CalibrationMetrics()
        
        report = metrics.comprehensive_calibration_report(y_true, y_prob, "Test Model")
        
        assert 'model_name' in report
        assert 'hosmer_lemeshow' in report
        assert 'expected_calibration_error' in report
        assert 'calibration_slope_intercept' in report
        assert 'summary' in report


class TestCalibrationRecalibrator:
    """Tests for CalibrationRecalibrator class."""
    
    @pytest.fixture
    def miscalibrated_predictions(self):
        """Generate miscalibrated predictions."""
        np.random.seed(42)
        n = 500
        y_true = np.random.binomial(1, 0.2, n)
        # Overconfident predictions
        y_prob = np.random.beta(1, 5, n)
        y_prob[y_true == 1] = np.random.beta(8, 2, y_true.sum())
        y_prob = np.clip(y_prob, 0.01, 0.99)
        return y_true, y_prob
    
    def test_platt_scaling(self, miscalibrated_predictions):
        """Test Platt scaling recalibration."""
        from src.evaluation.calibration import CalibrationRecalibrator
        
        y_true, y_prob = miscalibrated_predictions
        
        recalibrator = CalibrationRecalibrator()
        recalibrator.fit_platt_scaling(y_true, y_prob)
        
        y_prob_calibrated = recalibrator.transform(y_prob)
        
        # Calibrated predictions should be in [0, 1]
        assert np.all(y_prob_calibrated >= 0)
        assert np.all(y_prob_calibrated <= 1)
        
        # Mean should be closer to prevalence
        prevalence = y_true.mean()
        assert abs(y_prob_calibrated.mean() - prevalence) < abs(y_prob.mean() - prevalence) + 0.1
    
    def test_isotonic_calibration(self, miscalibrated_predictions):
        """Test isotonic regression recalibration."""
        from src.evaluation.calibration import CalibrationRecalibrator
        
        y_true, y_prob = miscalibrated_predictions
        
        recalibrator = CalibrationRecalibrator()
        recalibrator.fit_isotonic(y_true, y_prob)
        
        y_prob_calibrated = recalibrator.transform(y_prob)
        
        # Calibrated predictions should be in [0, 1]
        assert np.all(y_prob_calibrated >= 0)
        assert np.all(y_prob_calibrated <= 1)


class TestCompareCalibration:
    """Tests for compare_calibration function."""
    
    def test_compare_multiple_models(self):
        """Test comparing calibration across models."""
        from src.evaluation.calibration import compare_calibration
        
        np.random.seed(42)
        n = 500
        y_true = np.random.binomial(1, 0.2, n)
        
        predictions = {
            'Model A': np.random.beta(3, 7, n),
            'Model B': np.random.beta(2, 8, n)
        }
        
        comparison = compare_calibration(y_true, predictions)
        
        assert isinstance(comparison, pd.DataFrame)
        assert len(comparison) == 2
        assert 'Model' in comparison.columns
        assert 'ECE' in comparison.columns
        assert 'Calibration Slope' in comparison.columns
