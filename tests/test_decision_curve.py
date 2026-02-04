"""
Tests for Decision Curve Analysis module.
"""

import pytest
import numpy as np
import pandas as pd


class TestDecisionCurveAnalysis:
    """Tests for DecisionCurveAnalysis class."""
    
    @pytest.fixture
    def sample_predictions(self):
        """Generate sample predictions for testing."""
        np.random.seed(42)
        n = 500
        y_true = np.random.binomial(1, 0.15, n)
        y_prob = np.random.beta(2, 10, n)
        y_prob[y_true == 1] = np.random.beta(5, 3, y_true.sum())
        y_prob = np.clip(y_prob, 0.01, 0.99)
        return y_true, y_prob
    
    def test_calculate_net_benefit(self, sample_predictions):
        """Test net benefit calculation at single threshold."""
        from src.evaluation.decision_curve import DecisionCurveAnalysis
        
        y_true, y_prob = sample_predictions
        dca = DecisionCurveAnalysis()
        
        nb = dca.calculate_net_benefit(y_true, y_prob, threshold=0.10)
        
        # Net benefit should be a finite number
        assert np.isfinite(nb)
    
    def test_treat_all_benefit(self, sample_predictions):
        """Test treat-all strategy benefit."""
        from src.evaluation.decision_curve import DecisionCurveAnalysis
        
        y_true, _ = sample_predictions
        dca = DecisionCurveAnalysis()
        
        # At low threshold, treat-all should have positive benefit
        nb_low = dca.calculate_treat_all_benefit(y_true, threshold=0.05)
        assert nb_low > 0
        
        # At high threshold, treat-all should have negative benefit
        nb_high = dca.calculate_treat_all_benefit(y_true, threshold=0.50)
        assert nb_high < 0
    
    def test_treat_none_benefit(self):
        """Test treat-none strategy benefit."""
        from src.evaluation.decision_curve import DecisionCurveAnalysis
        
        dca = DecisionCurveAnalysis()
        nb = dca.calculate_treat_none_benefit()
        
        assert nb == 0.0
    
    def test_run_dca(self, sample_predictions):
        """Test running DCA for multiple models."""
        from src.evaluation.decision_curve import DecisionCurveAnalysis
        
        y_true, y_prob = sample_predictions
        
        predictions = {
            'Model A': y_prob,
            'Model B': np.random.beta(3, 7, len(y_prob))
        }
        
        dca = DecisionCurveAnalysis(threshold_range=(0.01, 0.50), n_thresholds=50)
        results = dca.run_dca(y_true, predictions)
        
        assert isinstance(results, pd.DataFrame)
        assert 'threshold' in results.columns
        assert 'Treat None' in results.columns
        assert 'Treat All' in results.columns
        assert 'Model A' in results.columns
        assert 'Model B' in results.columns
    
    def test_clinical_utility_metrics(self, sample_predictions):
        """Test clinical utility metrics calculation."""
        from src.evaluation.decision_curve import DecisionCurveAnalysis
        
        y_true, y_prob = sample_predictions
        dca = DecisionCurveAnalysis()
        
        metrics = dca.calculate_clinical_utility_metrics(
            y_true, y_prob, threshold_range=(0.05, 0.30)
        )
        
        assert 'integrated_net_benefit' in metrics
        assert 'mean_net_benefit' in metrics
        assert 'max_net_benefit' in metrics
        assert 'useful_threshold_range' in metrics
    
    def test_compare_models(self, sample_predictions):
        """Test model comparison."""
        from src.evaluation.decision_curve import DecisionCurveAnalysis
        
        y_true, y_prob = sample_predictions
        
        predictions = {
            'Model A': y_prob,
            'Model B': np.random.beta(3, 7, len(y_prob))
        }
        
        dca = DecisionCurveAnalysis()
        comparison = dca.compare_models(y_true, predictions)
        
        assert isinstance(comparison, pd.DataFrame)
        assert len(comparison) == 2
        assert 'model' in comparison.columns
    
    def test_calculate_nnt(self, sample_predictions):
        """Test NNT calculation."""
        from src.evaluation.decision_curve import DecisionCurveAnalysis
        
        y_true, y_prob = sample_predictions
        dca = DecisionCurveAnalysis()
        
        nnt_metrics = dca.calculate_nnt(y_true, y_prob, threshold=0.15)
        
        assert 'threshold' in nnt_metrics
        assert 'ppv' in nnt_metrics
        assert 'nnt' in nnt_metrics
        assert 'nns' in nnt_metrics
        
        # NNT should be >= 1
        assert nnt_metrics['nnt'] >= 1


class TestNetReclassificationIndex:
    """Tests for Net Reclassification Index class."""
    
    @pytest.fixture
    def two_model_predictions(self):
        """Generate predictions from two models."""
        np.random.seed(42)
        n = 500
        y_true = np.random.binomial(1, 0.15, n)
        
        # Old model (less accurate)
        y_prob_old = np.random.beta(2, 10, n)
        y_prob_old[y_true == 1] = np.random.beta(4, 4, y_true.sum())
        
        # New model (more accurate)
        y_prob_new = np.random.beta(2, 10, n)
        y_prob_new[y_true == 1] = np.random.beta(6, 3, y_true.sum())
        
        return y_true, y_prob_old, y_prob_new
    
    def test_categorical_nri(self, two_model_predictions):
        """Test categorical NRI calculation."""
        from src.evaluation.decision_curve import NetReclassificationIndex
        
        y_true, y_prob_old, y_prob_new = two_model_predictions
        
        nri = NetReclassificationIndex(risk_categories=[0.05, 0.10, 0.20])
        result = nri.calculate_categorical_nri(y_true, y_prob_old, y_prob_new)
        
        assert 'nri' in result
        assert 'nri_events' in result
        assert 'nri_non_events' in result
        assert 'events_reclassified_up' in result
        assert 'events_reclassified_down' in result
        
        # NRI should be between -2 and 2
        assert -2 <= result['nri'] <= 2
    
    def test_continuous_nri(self, two_model_predictions):
        """Test continuous NRI calculation."""
        from src.evaluation.decision_curve import NetReclassificationIndex
        
        y_true, y_prob_old, y_prob_new = two_model_predictions
        
        nri = NetReclassificationIndex()
        result = nri.calculate_continuous_nri(y_true, y_prob_old, y_prob_new)
        
        assert 'nri_continuous' in result
        assert 'nri_events' in result
        assert 'nri_non_events' in result
        
        # Continuous NRI should be between -2 and 2
        assert -2 <= result['nri_continuous'] <= 2
    
    def test_idi(self, two_model_predictions):
        """Test IDI calculation."""
        from src.evaluation.decision_curve import NetReclassificationIndex
        
        y_true, y_prob_old, y_prob_new = two_model_predictions
        
        nri = NetReclassificationIndex()
        result = nri.calculate_idi(y_true, y_prob_old, y_prob_new)
        
        assert 'idi' in result
        assert 'is_old' in result
        assert 'is_new' in result
        assert 'relative_idi' in result
    
    def test_comprehensive_comparison(self, two_model_predictions):
        """Test comprehensive model comparison."""
        from src.evaluation.decision_curve import NetReclassificationIndex
        
        y_true, y_prob_old, y_prob_new = two_model_predictions
        
        nri = NetReclassificationIndex()
        result = nri.comprehensive_comparison(
            y_true, y_prob_old, y_prob_new,
            old_name="Old Model", new_name="New Model"
        )
        
        assert 'models' in result
        assert 'auc_comparison' in result
        assert 'categorical_nri' in result
        assert 'continuous_nri' in result
        assert 'idi' in result
        assert 'summary' in result


class TestReclassificationTable:
    """Tests for reclassification table creation."""
    
    def test_create_reclassification_table(self):
        """Test reclassification table creation."""
        from src.evaluation.decision_curve import create_reclassification_table
        
        np.random.seed(42)
        n = 500
        y_true = np.random.binomial(1, 0.15, n)
        y_prob_old = np.random.beta(3, 7, n)
        y_prob_new = np.random.beta(3, 7, n)
        
        events_table, non_events_table = create_reclassification_table(
            y_true, y_prob_old, y_prob_new
        )
        
        assert isinstance(events_table, pd.DataFrame)
        assert isinstance(non_events_table, pd.DataFrame)
        
        # Tables should be square
        assert events_table.shape[0] == events_table.shape[1]
        
        # Sum should equal number of events/non-events
        assert events_table.values.sum() == y_true.sum()
        assert non_events_table.values.sum() == (1 - y_true).sum()
