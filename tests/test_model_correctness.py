"""
Tests for model correctness verification module.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


class TestNumericalComparison:
    """Tests for NumericalComparison utilities."""
    
    def test_arrays_close_identical(self):
        """Test arrays_close with identical arrays."""
        from src.models.model_correctness import NumericalComparison
        
        comp = NumericalComparison()
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0, 2.0, 3.0])
        
        is_close, stats = comp.arrays_close(a, b)
        
        assert is_close
        assert stats['max_diff'] == 0.0
        assert stats['correlation'] == 1.0
    
    def test_arrays_close_within_tolerance(self):
        """Test arrays_close with small differences."""
        from src.models.model_correctness import NumericalComparison
        
        comp = NumericalComparison()
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0 + 1e-7, 2.0 - 1e-7, 3.0 + 1e-7])
        
        is_close, stats = comp.arrays_close(a, b)
        
        assert is_close
        assert stats['max_diff'] < 1e-6
    
    def test_arrays_close_different(self):
        """Test arrays_close with different arrays."""
        from src.models.model_correctness import NumericalComparison
        
        comp = NumericalComparison()
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.1, 2.1, 3.1])
        
        is_close, stats = comp.arrays_close(a, b, rtol=1e-5, atol=1e-8)
        
        assert not is_close
        assert stats['max_diff'] > 0.05
    
    def test_arrays_close_shape_mismatch(self):
        """Test arrays_close with shape mismatch."""
        from src.models.model_correctness import NumericalComparison
        
        comp = NumericalComparison()
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0, 2.0])
        
        is_close, stats = comp.arrays_close(a, b)
        
        assert not is_close
        assert 'error' in stats
    
    def test_probabilities_close(self):
        """Test probabilities_close."""
        from src.models.model_correctness import NumericalComparison
        
        comp = NumericalComparison()
        p1 = np.array([0.1, 0.5, 0.9])
        p2 = np.array([0.1001, 0.5002, 0.8999])
        
        is_close, stats = comp.probabilities_close(p1, p2, atol=0.001)
        
        assert is_close
        assert stats['max_diff'] < 0.001
    
    def test_metrics_close(self):
        """Test metrics_close."""
        from src.models.model_correctness import NumericalComparison
        
        comp = NumericalComparison()
        
        # Close metrics
        is_close, stats = comp.metrics_close(0.85, 0.84, atol=0.02)
        assert is_close
        
        # Different metrics
        is_close, stats = comp.metrics_close(0.85, 0.75, atol=0.02)
        assert not is_close


class TestReferenceImplementations:
    """Tests for reference implementations."""
    
    def test_framingham_reference_male(self):
        """Test Framingham reference for male."""
        from src.models.model_correctness import ReferenceImplementations
        
        ref = ReferenceImplementations()
        
        # Test case: 55-year-old male, moderate risk factors
        risk = ref.compute_framingham_reference(
            age=55,
            sex=1,  # male
            total_cholesterol=220,
            hdl_cholesterol=45,
            systolic_bp=140,
            smoker=0,
            bp_treatment=0
        )
        
        # Risk should be between 0 and 1
        assert 0 <= risk <= 1
        # Moderate risk expected
        assert 0.05 <= risk <= 0.40
    
    def test_framingham_reference_female(self):
        """Test Framingham reference for female."""
        from src.models.model_correctness import ReferenceImplementations
        
        ref = ReferenceImplementations()
        
        # Test case: 55-year-old female, same risk factors
        risk = ref.compute_framingham_reference(
            age=55,
            sex=0,  # female
            total_cholesterol=220,
            hdl_cholesterol=45,
            systolic_bp=140,
            smoker=0,
            bp_treatment=0
        )
        
        # Risk should be between 0 and 1
        assert 0 <= risk <= 1
        # Female typically lower risk than male
        assert risk < 0.30
    
    def test_framingham_high_risk(self):
        """Test Framingham for high-risk individual."""
        from src.models.model_correctness import ReferenceImplementations
        
        ref = ReferenceImplementations()
        
        # High risk: older, smoker, high BP, poor cholesterol
        risk = ref.compute_framingham_reference(
            age=70,
            sex=1,
            total_cholesterol=280,
            hdl_cholesterol=30,
            systolic_bp=180,
            smoker=1,
            bp_treatment=1
        )
        
        # Should be high risk
        assert risk > 0.20
    
    def test_framingham_low_risk(self):
        """Test Framingham for low-risk individual."""
        from src.models.model_correctness import ReferenceImplementations
        
        ref = ReferenceImplementations()
        
        # Low risk: young, healthy
        risk = ref.compute_framingham_reference(
            age=35,
            sex=0,
            total_cholesterol=180,
            hdl_cholesterol=70,
            systolic_bp=110,
            smoker=0,
            bp_treatment=0
        )
        
        # Should be low risk
        assert risk < 0.05
    
    def test_ascvd_reference(self):
        """Test ASCVD reference calculation."""
        from src.models.model_correctness import ReferenceImplementations
        
        ref = ReferenceImplementations()
        
        risk = ref.compute_ascvd_reference(
            age=55,
            sex=1,
            race=0,  # white
            total_cholesterol=220,
            hdl_cholesterol=45,
            systolic_bp=140,
            bp_treatment=0,
            diabetes=0,
            smoker=0
        )
        
        # Risk should be valid
        assert 0 <= risk <= 1
    
    def test_sklearn_references_available(self):
        """Test that sklearn reference models can be created."""
        from src.models.model_correctness import ReferenceImplementations
        
        ref = ReferenceImplementations()
        
        gb = ref.get_sklearn_gradient_boosting()
        assert gb is not None
        
        rf = ref.get_sklearn_random_forest()
        assert rf is not None
        
        lr = ref.get_sklearn_logistic_regression()
        assert lr is not None


class TestModelCorrectnessVerifier:
    """Tests for ModelCorrectnessVerifier."""
    
    @pytest.fixture
    def sample_data(self):
        """Generate sample classification data."""
        X, y = make_classification(
            n_samples=500,
            n_features=20,
            n_informative=10,
            n_redundant=5,
            random_state=42
        )
        return X, y
    
    def test_verifier_initialization(self):
        """Test verifier initialization."""
        from src.models.model_correctness import ModelCorrectnessVerifier
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        assert verifier.random_state == 42
        assert len(verifier.verification_results) == 0
    
    def test_verify_gradient_boosting(self, sample_data):
        """Test gradient boosting verification."""
        from src.models.model_correctness import ModelCorrectnessVerifier
        from sklearn.ensemble import GradientBoostingClassifier
        
        X, y = sample_data
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        # Use sklearn model as "custom" (should pass)
        custom_model = GradientBoostingClassifier(
            n_estimators=50,
            max_depth=3,
            random_state=42
        )
        
        result = verifier.verify_gradient_boosting(custom_model, X, y)
        
        assert 'custom_auc' in result
        assert 'reference_auc' in result
        assert 'is_correct' in result
        assert result['custom_auc'] > 0.5  # Better than random
    
    def test_verify_deep_learning_model(self, sample_data):
        """Test deep learning model verification."""
        from src.models.model_correctness import ModelCorrectnessVerifier
        from sklearn.neural_network import MLPClassifier
        
        X, y = sample_data
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        # Use sklearn MLP as "custom"
        custom_model = MLPClassifier(
            hidden_layer_sizes=(50, 25),
            max_iter=200,
            random_state=42
        )
        
        result = verifier.verify_deep_learning_model(custom_model, X, y)
        
        assert 'custom_auc' in result
        assert 'reference_auc' in result
        assert 'is_competitive' in result
    
    def test_verify_clinical_risk_score(self):
        """Test clinical risk score verification."""
        from src.models.model_correctness import (
            ModelCorrectnessVerifier, ReferenceImplementations
        )
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        ref = ReferenceImplementations()
        
        # Use reference implementation as custom (should pass perfectly)
        result = verifier.verify_clinical_risk_score(
            custom_calculator=ref.compute_framingham_reference,
            score_type='framingham',
            n_samples=100
        )
        
        assert result['is_correct']
        assert result['correlation'] > 0.99  # Should be nearly perfect
    
    def test_generate_regression_tests(self, sample_data):
        """Test regression test generation."""
        from src.models.model_correctness import ModelCorrectnessVerifier
        from sklearn.ensemble import RandomForestClassifier
        
        X, y = sample_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        
        test_cases = verifier.generate_regression_tests(
            model, X_test, y_test, n_test_cases=5
        )
        
        assert len(test_cases) == 5
        for case in test_cases:
            assert 'input' in case
            assert 'expected_proba' in case
            assert 'expected_pred' in case
    
    def test_run_regression_tests(self, sample_data):
        """Test running regression tests."""
        from src.models.model_correctness import ModelCorrectnessVerifier
        from sklearn.ensemble import RandomForestClassifier
        
        X, y = sample_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        
        # Generate test cases
        test_cases = verifier.generate_regression_tests(
            model, X_test, y_test, n_test_cases=5
        )
        
        # Run tests (should all pass since same model)
        results = verifier.run_regression_tests(model, test_cases)
        
        assert results['total'] == 5
        assert results['passed'] == 5
        assert results['failed'] == 0
        assert results['pass_rate'] == 1.0
    
    def test_run_all_verifications(self, sample_data):
        """Test running all verifications."""
        from src.models.model_correctness import ModelCorrectnessVerifier
        from sklearn.ensemble import GradientBoostingClassifier
        
        X, y = sample_data
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        models = {
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=50, random_state=42
            )
        }
        
        summary = verifier.run_all_verifications(models, X, y)
        
        assert 'total_verifications' in summary
        assert 'passed' in summary
        assert 'pass_rate' in summary


class TestVerificationReport:
    """Tests for verification report generation."""
    
    def test_create_verification_report(self, tmp_path):
        """Test report creation."""
        from src.models.model_correctness import (
            ModelCorrectnessVerifier, create_verification_report
        )
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.datasets import make_classification
        
        X, y = make_classification(n_samples=200, n_features=10, random_state=42)
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        model = GradientBoostingClassifier(n_estimators=20, random_state=42)
        verifier.verify_gradient_boosting(model, X, y)
        
        # Generate report
        report = create_verification_report(verifier)
        
        assert "VERIFICATION REPORT" in report
        assert "gradient_boosting" in report
        assert "SUMMARY" in report
    
    def test_save_verification_report(self, tmp_path):
        """Test saving report to file."""
        from src.models.model_correctness import (
            ModelCorrectnessVerifier, create_verification_report
        )
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.datasets import make_classification
        
        X, y = make_classification(n_samples=200, n_features=10, random_state=42)
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        model = GradientBoostingClassifier(n_estimators=20, random_state=42)
        verifier.verify_gradient_boosting(model, X, y)
        
        # Save report
        output_path = tmp_path / "verification_report.txt"
        report = create_verification_report(verifier, str(output_path))
        
        assert output_path.exists()
        with open(output_path) as f:
            content = f.read()
        assert "VERIFICATION REPORT" in content


class TestIntegrationWithCustomModels:
    """Integration tests with custom project models."""
    
    @pytest.fixture
    def sample_data(self):
        """Generate sample data."""
        X, y = make_classification(
            n_samples=300,
            n_features=15,
            n_informative=8,
            random_state=42
        )
        return X, y
    
    def test_verify_custom_gradient_boosting(self, sample_data):
        """Test verification of custom GradientBoostingModel."""
        from src.models.model_correctness import ModelCorrectnessVerifier
        
        try:
            from src.models.gradient_boosting import GradientBoostingModel
        except ImportError:
            pytest.skip("GradientBoostingModel not available")
        
        X, y = sample_data
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        # Use config dict to pass parameters
        custom_model = GradientBoostingModel(
            model_type='xgboost',
            config={'n_estimators': 50, 'max_depth': 3}
        )
        
        result = verifier.verify_gradient_boosting(custom_model, X, y)
        
        assert result['custom_auc'] > 0.5
        # Custom model should be reasonably close to reference
        assert result['correlation'] > 0.7
    
    def test_verify_custom_clinical_scores(self):
        """Test verification of custom clinical risk scores."""
        from src.models.model_correctness import ModelCorrectnessVerifier
        
        try:
            from src.models.clinical_risk_scores import FraminghamRiskScore
        except ImportError:
            pytest.skip("FraminghamRiskScore not available")
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        framingham = FraminghamRiskScore()
        
        # Create wrapper function that takes a dict and creates DataFrame
        def custom_calculator(case):
            # FraminghamRiskScore.calculate_risk expects a DataFrame
            df = pd.DataFrame([{
                'age': case['age'],
                'sex': case['sex'],
                'total_cholesterol': case['total_cholesterol'],
                'hdl_cholesterol': case['hdl_cholesterol'],
                'systolic_bp': case['systolic_bp'],
                'smoking': case['smoker'],
                'bp_treatment': case['bp_treatment'],
                'diabetes': 0  # Required field
            }])
            risks = framingham.calculate_risk(df)
            return risks[0]
        
        result = verifier.verify_clinical_risk_score(
            custom_calculator=custom_calculator,
            score_type='framingham',
            n_samples=50
        )
        
        # Should have high correlation with reference
        assert result['correlation'] > 0.8


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_verification_results(self):
        """Test report with no verifications."""
        from src.models.model_correctness import (
            ModelCorrectnessVerifier, create_verification_report
        )
        
        verifier = ModelCorrectnessVerifier(verbose=False)
        report = create_verification_report(verifier)
        
        assert "0/0" in report
    
    def test_extreme_risk_values(self):
        """Test Framingham with extreme values."""
        from src.models.model_correctness import ReferenceImplementations
        
        ref = ReferenceImplementations()
        
        # Very young
        risk_young = ref.compute_framingham_reference(
            age=25, sex=0, total_cholesterol=150,
            hdl_cholesterol=80, systolic_bp=100,
            smoker=0, bp_treatment=0
        )
        assert 0 <= risk_young <= 1
        
        # Very old with all risk factors
        risk_old = ref.compute_framingham_reference(
            age=85, sex=1, total_cholesterol=350,
            hdl_cholesterol=20, systolic_bp=200,
            smoker=1, bp_treatment=1
        )
        assert 0 <= risk_old <= 1
    
    def test_regression_test_with_modified_model(self):
        """Test that regression tests detect model changes."""
        from src.models.model_correctness import ModelCorrectnessVerifier
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.datasets import make_classification
        
        X, y = make_classification(n_samples=200, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        verifier = ModelCorrectnessVerifier(random_state=42, verbose=False)
        
        # Train original model
        model1 = RandomForestClassifier(n_estimators=50, random_state=42)
        model1.fit(X_train, y_train)
        
        # Generate test cases
        test_cases = verifier.generate_regression_tests(
            model1, X_test, y_test, n_test_cases=5
        )
        
        # Train different model
        model2 = RandomForestClassifier(n_estimators=50, random_state=123)
        model2.fit(X_train, y_train)
        
        # Run tests with different model (should fail some)
        results = verifier.run_regression_tests(model2, test_cases, tolerance=1e-6)
        
        # Different random state should produce different predictions
        assert results['failed'] > 0 or results['passed'] < results['total']
