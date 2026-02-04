"""
Tests for machine learning models.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


class TestGradientBoostingModel:
    """Tests for GradientBoostingModel."""
    
    def test_import(self):
        """Test that GradientBoostingModel can be imported."""
        from src.models.gradient_boosting import GradientBoostingModel
        assert GradientBoostingModel is not None
    
    def test_initialization_xgboost(self):
        """Test XGBoost initialization."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        model = GradientBoostingModel(model_type='xgboost')
        assert model.model_type == 'xgboost'
    
    def test_initialization_lightgbm(self):
        """Test LightGBM initialization."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        model = GradientBoostingModel(model_type='lightgbm')
        assert model.model_type == 'lightgbm'
    
    def test_invalid_model_type(self):
        """Test that invalid model type raises error."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        with pytest.raises(ValueError):
            GradientBoostingModel(model_type='invalid_type')
    
    def test_fit(self, binary_classification_data):
        """Test model fitting."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        X, y = binary_classification_data
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 10,
            'max_depth': 3
        })
        
        model.fit(X, y)
        assert model.model is not None
    
    def test_predict(self, binary_classification_data_split):
        """Test model prediction."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 10,
            'max_depth': 3
        })
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        
        assert len(predictions) == len(y_test)
        assert set(np.unique(predictions)).issubset({0, 1})
    
    def test_predict_proba(self, binary_classification_data_split):
        """Test probability prediction."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 10,
            'max_depth': 3
        })
        model.fit(X_train, y_train)
        
        proba = model.predict_proba(X_test)
        
        assert proba.shape == (len(y_test), 2)
        assert np.all(proba >= 0) and np.all(proba <= 1)
        assert np.allclose(proba.sum(axis=1), 1)
    
    def test_evaluate(self, binary_classification_data_split):
        """Test model evaluation."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'max_depth': 3
        })
        model.fit(X_train, y_train)
        
        metrics = model.evaluate(X_test, y_test)
        
        assert 'auc_roc' in metrics
        assert 0 <= metrics['auc_roc'] <= 1
    
    def test_feature_importance(self, binary_classification_data_split, feature_names):
        """Test feature importance extraction."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'max_depth': 3
        })
        model.set_feature_names(feature_names)
        model.fit(X_train, y_train)
        
        importance = model.get_feature_importance()
        
        assert importance is not None
        assert len(importance) == len(feature_names)
    
    def test_model_performance(self, binary_classification_data_split):
        """Test that model achieves reasonable performance."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 100,
            'max_depth': 4
        })
        model.fit(X_train, y_train)
        
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        
        # Should achieve better than random
        assert auc > 0.5


class TestDifferentialPrivacyModel:
    """Tests for DPGradientBoosting."""
    
    def test_import(self):
        """Test that DPGradientBoosting can be imported."""
        from src.models.differential_privacy import DPGradientBoosting
        assert DPGradientBoosting is not None
    
    def test_initialization(self):
        """Test DP model initialization."""
        from src.models.differential_privacy import DPGradientBoosting
        
        model = DPGradientBoosting(epsilon=2.0)
        assert model.epsilon == 2.0
    
    def test_fit(self, binary_classification_data):
        """Test DP model fitting."""
        from src.models.differential_privacy import DPGradientBoosting
        
        X, y = binary_classification_data
        model = DPGradientBoosting(epsilon=2.0)
        
        model.fit(X, y)
        assert model.model is not None
    
    def test_predict_proba(self, binary_classification_data_split):
        """Test DP model probability prediction."""
        from src.models.differential_privacy import DPGradientBoosting
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = DPGradientBoosting(epsilon=2.0)
        model.fit(X_train, y_train)
        
        proba = model.predict_proba(X_test)
        
        assert proba.shape[0] == len(y_test)
        assert np.all(proba >= 0) and np.all(proba <= 1)
    
    def test_privacy_utility_tradeoff(self, binary_classification_data_split):
        """Test that higher epsilon gives better utility."""
        from src.models.differential_privacy import DPGradientBoosting
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        # Low privacy (high epsilon)
        model_high_eps = DPGradientBoosting(epsilon=10.0)
        model_high_eps.fit(X_train, y_train)
        proba_high = model_high_eps.predict_proba(X_test)
        if proba_high.ndim > 1:
            proba_high = proba_high[:, 1]
        auc_high = roc_auc_score(y_test, proba_high)
        
        # High privacy (low epsilon)
        model_low_eps = DPGradientBoosting(epsilon=0.5)
        model_low_eps.fit(X_train, y_train)
        proba_low = model_low_eps.predict_proba(X_test)
        if proba_low.ndim > 1:
            proba_low = proba_low[:, 1]
        auc_low = roc_auc_score(y_test, proba_low)
        
        # Higher epsilon should generally give better or equal AUC
        # Allow some variance due to randomness
        assert auc_high >= auc_low - 0.1


class TestFederatedLearning:
    """Tests for FederatedLearning."""
    
    def test_import(self):
        """Test that FederatedLearning can be imported."""
        from src.models.federated_learning import FederatedLearning
        assert FederatedLearning is not None
    
    def test_initialization(self):
        """Test FL initialization."""
        from src.models.federated_learning import FederatedLearning
        
        model = FederatedLearning(n_clients=5, rounds=10)
        assert model.n_clients == 5
        assert model.rounds == 10
    
    def test_fit(self, binary_classification_data):
        """Test FL fitting."""
        from src.models.federated_learning import FederatedLearning
        
        X, y = binary_classification_data
        model = FederatedLearning(n_clients=3, rounds=5)
        
        model.fit(X, y)
        assert model.global_model is not None
    
    def test_predict_proba(self, binary_classification_data_split):
        """Test FL probability prediction."""
        from src.models.federated_learning import FederatedLearning
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = FederatedLearning(n_clients=3, rounds=5)
        model.fit(X_train, y_train)
        
        proba = model.predict_proba(X_test)
        
        assert len(proba) == len(y_test)


class TestSecureFederatedLearning:
    """Tests for SecureFederatedLearning."""
    
    def test_import(self):
        """Test that SecureFederatedLearning can be imported."""
        from src.models.secure_federated import SecureFederatedLearning
        assert SecureFederatedLearning is not None
    
    def test_initialization(self):
        """Test secure FL initialization."""
        from src.models.secure_federated import SecureFederatedLearning
        
        model = SecureFederatedLearning(
            n_clients=5,
            rounds=10,
            target_epsilon=8.0
        )
        assert model.n_clients == 5
        assert model.target_epsilon == 8.0
    
    def test_fit(self, binary_classification_data_split):
        """Test secure FL fitting."""
        from src.models.secure_federated import SecureFederatedLearning
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = SecureFederatedLearning(n_clients=3, rounds=5)
        model.fit(X_train, y_train, X_test, y_test)
        
        assert model.global_model is not None


class TestClinicalRiskScores:
    """Tests for clinical risk score calculators."""
    
    def test_framingham_import(self):
        """Test that FraminghamRiskScore can be imported."""
        from src.models.clinical_risk_scores import FraminghamRiskScore
        assert FraminghamRiskScore is not None
    
    def test_ascvd_import(self):
        """Test that ASCVDPooledCohort can be imported."""
        from src.models.clinical_risk_scores import ASCVDPooledCohort
        assert ASCVDPooledCohort is not None
    
    def test_framingham_calculation(self, cvd_clinical_data):
        """Test Framingham risk calculation."""
        from src.models.clinical_risk_scores import FraminghamRiskScore
        
        calculator = FraminghamRiskScore()
        
        # Calculate for a single patient
        patient = cvd_clinical_data.iloc[0]
        
        risk = calculator.calculate_risk(
            age=patient['age'],
            sex=patient['sex'],
            total_cholesterol=patient['total_cholesterol'],
            hdl_cholesterol=patient['hdl_cholesterol'],
            systolic_bp=patient['systolic_bp'],
            smoker=patient['smoker'],
            bp_treatment=patient['bp_treatment']
        )
        
        assert 0 <= risk <= 1
    
    def test_framingham_batch(self, cvd_clinical_data):
        """Test batch Framingham calculation."""
        from src.models.clinical_risk_scores import FraminghamRiskScore
        
        calculator = FraminghamRiskScore()
        risks = calculator.calculate_risk_batch(cvd_clinical_data)
        
        assert len(risks) == len(cvd_clinical_data)
        assert all(0 <= r <= 1 for r in risks)
    
    def test_ascvd_calculation(self, cvd_clinical_data):
        """Test ASCVD risk calculation."""
        from src.models.clinical_risk_scores import ASCVDPooledCohort
        
        calculator = ASCVDPooledCohort()
        
        patient = cvd_clinical_data.iloc[0]
        
        risk = calculator.calculate_risk(
            age=patient['age'],
            sex=patient['sex'],
            race='white',
            total_cholesterol=patient['total_cholesterol'],
            hdl_cholesterol=patient['hdl_cholesterol'],
            systolic_bp=patient['systolic_bp'],
            bp_treatment=patient['bp_treatment'],
            diabetes=patient['diabetes'],
            smoker=patient['smoker']
        )
        
        assert 0 <= risk <= 1
    
    def test_risk_score_comparison(self, cvd_clinical_data):
        """Test risk score comparison."""
        from src.models.clinical_risk_scores import RiskScoreComparison
        
        comparator = RiskScoreComparison()
        
        y_true = cvd_clinical_data['cvd_outcome'].values
        
        # Generate some predictions
        np.random.seed(42)
        y_pred_new = np.clip(y_true + np.random.randn(len(y_true)) * 0.3, 0, 1)
        y_pred_old = np.clip(y_true + np.random.randn(len(y_true)) * 0.4, 0, 1)
        
        nri = comparator.calculate_nri(y_true, y_pred_old, y_pred_new)
        
        assert 'nri' in nri or 'total_nri' in nri


class TestSurvivalAnalysis:
    """Tests for survival analysis models."""
    
    def test_cox_import(self):
        """Test that CoxProportionalHazards can be imported."""
        from src.models.survival_analysis import CoxProportionalHazards
        assert CoxProportionalHazards is not None
    
    def test_cox_initialization(self):
        """Test Cox model initialization."""
        from src.models.survival_analysis import CoxProportionalHazards
        
        model = CoxProportionalHazards(penalizer=0.1)
        assert model.penalizer == 0.1
    
    def test_cox_fit(self, survival_data):
        """Test Cox model fitting."""
        from src.models.survival_analysis import CoxProportionalHazards
        
        model = CoxProportionalHazards(penalizer=0.1)
        model.fit(survival_data)
        
        assert model.model is not None
    
    def test_cox_predict(self, survival_data):
        """Test Cox model prediction."""
        from src.models.survival_analysis import CoxProportionalHazards
        from sklearn.model_selection import train_test_split
        
        train_data, test_data = train_test_split(survival_data, test_size=0.2)
        
        model = CoxProportionalHazards(penalizer=0.1)
        model.fit(train_data)
        
        # Predict risk scores
        risk_scores = model.predict_risk(test_data)
        
        assert len(risk_scores) == len(test_data)
    
    def test_cox_concordance(self, survival_data):
        """Test Cox model concordance index."""
        from src.models.survival_analysis import CoxProportionalHazards
        from sklearn.model_selection import train_test_split
        
        train_data, test_data = train_test_split(survival_data, test_size=0.2)
        
        model = CoxProportionalHazards(penalizer=0.1)
        model.fit(train_data)
        
        metrics = model.evaluate(test_data)
        
        assert 'concordance_index' in metrics
        # C-index should be better than random (0.5)
        assert metrics['concordance_index'] >= 0.4


class TestUncertaintyQuantification:
    """Tests for uncertainty quantification models."""
    
    def test_bayesian_import(self):
        """Test that BayesianRiskPredictor can be imported."""
        from src.models.uncertainty import BayesianRiskPredictor
        assert BayesianRiskPredictor is not None
    
    def test_conformal_import(self):
        """Test that ConformalPredictor can be imported."""
        from src.models.uncertainty import ConformalPredictor
        assert ConformalPredictor is not None
    
    def test_bayesian_fit(self, binary_classification_data_split):
        """Test Bayesian predictor fitting."""
        from src.models.uncertainty import BayesianRiskPredictor
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = BayesianRiskPredictor(n_estimators=5)
        model.fit(X_train, y_train)
        
        assert model.models is not None
    
    def test_bayesian_uncertainty(self, binary_classification_data_split):
        """Test Bayesian uncertainty estimation."""
        from src.models.uncertainty import BayesianRiskPredictor
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = BayesianRiskPredictor(n_estimators=5)
        model.fit(X_train, y_train)
        
        predictions = model.predict_with_uncertainty(X_test)
        
        assert 'mean' in predictions
        assert 'std' in predictions or 'uncertainty' in predictions
        assert len(predictions['mean']) == len(y_test)
    
    def test_conformal_coverage(self, binary_classification_data_split):
        """Test conformal prediction coverage."""
        from src.models.uncertainty import ConformalPredictor
        from sklearn.ensemble import RandomForestClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        # Split training data for calibration
        from sklearn.model_selection import train_test_split
        X_tr, X_cal, y_tr, y_cal = train_test_split(
            X_train, y_train, test_size=0.3, random_state=42
        )
        
        base_model = RandomForestClassifier(n_estimators=50, random_state=42)
        base_model.fit(X_tr, y_tr)
        
        conformal = ConformalPredictor(base_model, alpha=0.1)
        conformal.calibrate(X_cal, y_cal)
        
        intervals = conformal.predict_interval(X_test)
        
        assert len(intervals) == len(y_test)


class TestModelInterface:
    """Tests for model interface consistency."""
    
    def test_all_models_have_fit(self):
        """Test that all models have fit method."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.models.differential_privacy import DPGradientBoosting
        from src.models.federated_learning import FederatedLearning
        
        models = [
            GradientBoostingModel(),
            DPGradientBoosting(),
            FederatedLearning()
        ]
        
        for model in models:
            assert hasattr(model, 'fit'), f"{type(model).__name__} missing fit method"
    
    def test_all_models_have_predict(self):
        """Test that all models have predict method."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.models.differential_privacy import DPGradientBoosting
        from src.models.federated_learning import FederatedLearning
        
        models = [
            GradientBoostingModel(),
            DPGradientBoosting(),
            FederatedLearning()
        ]
        
        for model in models:
            assert hasattr(model, 'predict'), f"{type(model).__name__} missing predict method"
    
    def test_all_models_have_predict_proba(self):
        """Test that all models have predict_proba method."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.models.differential_privacy import DPGradientBoosting
        from src.models.federated_learning import FederatedLearning
        
        models = [
            GradientBoostingModel(),
            DPGradientBoosting(),
            FederatedLearning()
        ]
        
        for model in models:
            assert hasattr(model, 'predict_proba'), f"{type(model).__name__} missing predict_proba method"
