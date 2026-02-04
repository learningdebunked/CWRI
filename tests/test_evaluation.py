"""
Tests for evaluation metrics and validation modules.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


class TestCVDMetrics:
    """Tests for CVDMetrics class."""
    
    def test_import(self):
        """Test that CVDMetrics can be imported."""
        from src.evaluation.metrics import CVDMetrics
        assert CVDMetrics is not None
    
    def test_initialization(self):
        """Test CVDMetrics initialization."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        assert metrics is not None
    
    def test_auc_roc(self):
        """Test AUC-ROC calculation."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_proba = np.clip(y_true + np.random.randn(100) * 0.3, 0, 1)
        
        auc = metrics.calculate_auc_roc(y_true, y_proba)
        
        assert 0 <= auc <= 1
        # Should be better than random since y_proba is correlated with y_true
        assert auc > 0.6
    
    def test_auc_pr(self):
        """Test AUC-PR calculation."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_proba = np.clip(y_true + np.random.randn(100) * 0.3, 0, 1)
        
        auc_pr = metrics.calculate_auc_pr(y_true, y_proba)
        
        assert 0 <= auc_pr <= 1
    
    def test_brier_score(self):
        """Test Brier score calculation."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        
        # Perfect predictions
        brier_perfect = metrics.calculate_brier_score(y_true, y_true.astype(float))
        
        # Random predictions
        y_random = np.random.rand(100)
        brier_random = metrics.calculate_brier_score(y_true, y_random)
        
        # Perfect should be better (lower) than random
        assert brier_perfect < brier_random
        assert 0 <= brier_perfect <= 1
    
    def test_calibration_error(self):
        """Test Expected Calibration Error."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 200)
        y_proba = np.clip(y_true + np.random.randn(200) * 0.2, 0.01, 0.99)
        
        ece = metrics.calculate_calibration_error(y_true, y_proba)
        
        assert ece >= 0
        assert ece <= 1
    
    def test_sensitivity_specificity(self):
        """Test sensitivity and specificity calculation."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 0, 1, 1, 1])
        
        sens = metrics.calculate_sensitivity(y_true, y_pred)
        spec = metrics.calculate_specificity(y_true, y_pred)
        
        # 3 out of 4 positives correctly identified
        assert sens == 0.75
        # 2 out of 4 negatives correctly identified
        assert spec == 0.5
    
    def test_net_benefit(self):
        """Test Net Benefit calculation."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_proba = np.clip(y_true + np.random.randn(100) * 0.3, 0, 1)
        
        nb = metrics.calculate_net_benefit(y_true, y_proba, threshold=0.5)
        
        # Net benefit can be negative, zero, or positive
        assert isinstance(nb, float)
    
    def test_calculate_all_metrics(self):
        """Test comprehensive metrics calculation."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_proba = np.clip(y_true + np.random.randn(100) * 0.3, 0, 1)
        
        all_metrics = metrics.calculate_all_metrics(y_true, y_proba)
        
        assert isinstance(all_metrics, dict)
        assert 'auc_roc' in all_metrics
        assert 'brier_score' in all_metrics
    
    def test_bootstrap_confidence_interval(self):
        """Test bootstrap confidence interval calculation."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_proba = np.clip(y_true + np.random.randn(100) * 0.3, 0, 1)
        
        ci = metrics.bootstrap_ci(y_true, y_proba, metric='auc_roc', n_bootstrap=100)
        
        assert 'lower' in ci or len(ci) == 2
        if isinstance(ci, dict):
            assert ci['lower'] <= ci['upper']
        else:
            assert ci[0] <= ci[1]


class TestModelValidator:
    """Tests for ModelValidator class."""
    
    def test_import(self):
        """Test that ModelValidator can be imported."""
        from src.evaluation.validation import ModelValidator
        assert ModelValidator is not None
    
    def test_initialization(self):
        """Test ModelValidator initialization."""
        from src.evaluation.validation import ModelValidator
        
        validator = ModelValidator()
        assert validator is not None
    
    def test_cross_validate(self, sklearn_classifier):
        """Test cross-validation."""
        from src.evaluation.validation import ModelValidator
        from sklearn.ensemble import RandomForestClassifier
        
        model, X_test, y_test = sklearn_classifier
        
        # Get full data for CV
        np.random.seed(42)
        X = np.random.randn(200, 20)
        y = np.random.randint(0, 2, 200)
        
        validator = ModelValidator()
        
        # Create fresh model for CV
        cv_model = RandomForestClassifier(n_estimators=20, random_state=42)
        
        results = validator.cross_validate(cv_model, X, y, n_folds=3)
        
        assert 'fold_results' in results or 'summary' in results
    
    def test_temporal_validation(self):
        """Test temporal validation."""
        from src.evaluation.validation import ModelValidator
        from sklearn.ensemble import RandomForestClassifier
        
        validator = ModelValidator()
        
        # Create time-ordered data
        np.random.seed(42)
        n = 200
        X = np.random.randn(n, 10)
        y = np.random.randint(0, 2, n)
        
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        
        if hasattr(validator, 'temporal_validate'):
            results = validator.temporal_validate(model, X, y, n_splits=3)
            assert results is not None
    
    def test_subgroup_analysis(self, binary_classification_data):
        """Test subgroup analysis."""
        from src.evaluation.validation import ModelValidator
        from sklearn.ensemble import RandomForestClassifier
        
        X, y = binary_classification_data
        
        # Create subgroups
        subgroups = (X[:, 0] > 0).astype(int)
        
        validator = ModelValidator()
        
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        model.fit(X, y)
        
        y_proba = model.predict_proba(X)[:, 1]
        
        if hasattr(validator, 'subgroup_analysis'):
            results = validator.subgroup_analysis(y, y_proba, subgroups)
            assert results is not None


class TestExternalValidation:
    """Tests for ExternalValidationFramework."""
    
    def test_import(self):
        """Test that ExternalValidationFramework can be imported."""
        from src.evaluation.external_validation import ExternalValidationFramework
        assert ExternalValidationFramework is not None
    
    def test_initialization(self):
        """Test framework initialization."""
        from src.evaluation.external_validation import ExternalValidationFramework
        from sklearn.ensemble import RandomForestClassifier
        
        model = RandomForestClassifier(n_estimators=10)
        framework = ExternalValidationFramework(model)
        
        assert framework.model is model
    
    def test_validate_external(self, binary_classification_data_split):
        """Test external validation."""
        from src.evaluation.external_validation import ExternalValidationFramework
        from sklearn.ensemble import RandomForestClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        
        framework = ExternalValidationFramework(model)
        
        # Use test set as "external" data
        results = framework.validate(X_test, y_test)
        
        assert results is not None
        assert 'auc_roc' in results or 'discrimination' in results
    
    def test_calibration_comparison(self, binary_classification_data_split):
        """Test calibration comparison."""
        from src.evaluation.external_validation import ExternalValidationFramework
        from sklearn.ensemble import RandomForestClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        
        framework = ExternalValidationFramework(model)
        
        if hasattr(framework, 'compare_calibration'):
            results = framework.compare_calibration(
                X_train, y_train,  # Development
                X_test, y_test     # External
            )
            assert results is not None
    
    def test_transportability_analysis(self, binary_classification_data_split):
        """Test transportability analysis."""
        from src.evaluation.external_validation import ExternalValidationFramework
        from sklearn.ensemble import RandomForestClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        
        framework = ExternalValidationFramework(model)
        
        if hasattr(framework, 'transportability_analysis'):
            results = framework.transportability_analysis(
                X_train, y_train,
                X_test, y_test
            )
            assert results is not None


class TestMetricsEdgeCases:
    """Tests for edge cases in metrics calculation."""
    
    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.0, 0.0, 1.0, 1.0])
        
        auc = metrics.calculate_auc_roc(y_true, y_proba)
        brier = metrics.calculate_brier_score(y_true, y_proba)
        
        assert auc == 1.0
        assert brier == 0.0
    
    def test_worst_predictions(self):
        """Test metrics with worst predictions."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([1.0, 1.0, 0.0, 0.0])  # Completely wrong
        
        auc = metrics.calculate_auc_roc(y_true, y_proba)
        
        assert auc == 0.0
    
    def test_all_same_class(self):
        """Test metrics when all samples are same class."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        y_true = np.array([1, 1, 1, 1])
        y_proba = np.array([0.8, 0.9, 0.7, 0.85])
        
        # AUC is undefined when only one class
        # Should handle gracefully
        try:
            auc = metrics.calculate_auc_roc(y_true, y_proba)
            # If it doesn't raise, should return some value
            assert auc is not None
        except ValueError:
            # Expected - AUC undefined for single class
            pass
    
    def test_empty_arrays(self):
        """Test metrics with empty arrays."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        y_true = np.array([])
        y_proba = np.array([])
        
        # Should handle gracefully
        try:
            auc = metrics.calculate_auc_roc(y_true, y_proba)
        except (ValueError, IndexError):
            # Expected for empty arrays
            pass
    
    def test_single_sample(self):
        """Test metrics with single sample."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        y_true = np.array([1])
        y_proba = np.array([0.8])
        
        brier = metrics.calculate_brier_score(y_true, y_proba)
        
        # Brier score should work with single sample
        assert brier == (1 - 0.8) ** 2


class TestMetricsConsistency:
    """Tests for metrics consistency and correctness."""
    
    def test_auc_matches_sklearn(self):
        """Test that AUC matches sklearn implementation."""
        from src.evaluation.metrics import CVDMetrics
        from sklearn.metrics import roc_auc_score
        
        metrics = CVDMetrics()
        
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_proba = np.random.rand(100)
        
        our_auc = metrics.calculate_auc_roc(y_true, y_proba)
        sklearn_auc = roc_auc_score(y_true, y_proba)
        
        assert abs(our_auc - sklearn_auc) < 1e-10
    
    def test_brier_matches_sklearn(self):
        """Test that Brier score matches sklearn implementation."""
        from src.evaluation.metrics import CVDMetrics
        from sklearn.metrics import brier_score_loss
        
        metrics = CVDMetrics()
        
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_proba = np.random.rand(100)
        
        our_brier = metrics.calculate_brier_score(y_true, y_proba)
        sklearn_brier = brier_score_loss(y_true, y_proba)
        
        assert abs(our_brier - sklearn_brier) < 1e-10
    
    def test_metrics_deterministic(self):
        """Test that metrics are deterministic."""
        from src.evaluation.metrics import CVDMetrics
        
        metrics = CVDMetrics()
        
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_proba = np.random.rand(100)
        
        result1 = metrics.calculate_all_metrics(y_true, y_proba)
        result2 = metrics.calculate_all_metrics(y_true, y_proba)
        
        for key in result1:
            if isinstance(result1[key], float):
                assert result1[key] == result2[key], f"Metric {key} not deterministic"
