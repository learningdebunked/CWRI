"""
Integration tests for the complete CVD risk prediction pipeline.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil


@pytest.mark.integration
class TestEndToEndPipeline:
    """End-to-end integration tests."""
    
    def test_data_to_features_pipeline(self, transaction_data, wearable_data, cvd_clinical_data):
        """Test data loading to feature extraction pipeline."""
        from src.features.transaction_features import TransactionFeatureExtractor
        from src.features.wearable_features import WearableFeatureExtractor
        
        # Extract transaction features
        tx_extractor = TransactionFeatureExtractor()
        tx_features = tx_extractor.extract_features(transaction_data)
        
        assert isinstance(tx_features, pd.DataFrame)
        assert len(tx_features) > 0
        
        # Extract wearable features
        wear_extractor = WearableFeatureExtractor()
        wear_features = wear_extractor.extract_features(wearable_data)
        
        assert isinstance(wear_features, pd.DataFrame)
        assert len(wear_features) > 0
    
    def test_features_to_model_pipeline(self, binary_classification_data_split):
        """Test feature extraction to model training pipeline."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.evaluation.metrics import CVDMetrics
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        # Train model
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'max_depth': 3
        })
        model.fit(X_train, y_train)
        
        # Predict
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        metrics = CVDMetrics()
        results = metrics.calculate_all_metrics(y_test, y_proba)
        
        assert 'auc_roc' in results
        assert results['auc_roc'] > 0.5
    
    def test_model_to_counterfactual_pipeline(self, binary_classification_data_split, feature_names):
        """Test model training to counterfactual analysis pipeline."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.counterfactual.simulator import CounterfactualSimulator
        from src.counterfactual.interventions import BehavioralIntervention
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        # Train model
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'max_depth': 3
        })
        model.fit(X_train, y_train)
        
        # Create simulator
        simulator = CounterfactualSimulator(model.model, feature_names=feature_names)
        
        # Create intervention
        intervention = BehavioralIntervention(
            name="test_intervention",
            target_feature=feature_names[0],
            effect_size=1.0,
            effect_type="additive"
        )
        
        # Simulate
        results = simulator.simulate(X_test, intervention)
        
        assert results is not None
    
    def test_complete_analysis_flow(self, binary_classification_data_split, feature_names):
        """Test complete analysis flow."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.evaluation.metrics import CVDMetrics
        from src.evaluation.validation import ModelValidator
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        # 1. Train model
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'max_depth': 3
        })
        model.set_feature_names(feature_names)
        model.fit(X_train, y_train)
        
        # 2. Evaluate
        metrics = CVDMetrics()
        y_proba = model.predict_proba(X_test)[:, 1]
        eval_results = metrics.calculate_all_metrics(y_test, y_proba)
        
        # 3. Validate
        validator = ModelValidator()
        # Use smaller dataset for CV
        X_small = np.vstack([X_train[:100], X_test[:50]])
        y_small = np.concatenate([y_train[:100], y_test[:50]])
        
        cv_results = validator.cross_validate(
            GradientBoostingModel(model_type='xgboost', config={'n_estimators': 20}),
            X_small, y_small, n_folds=3
        )
        
        # 4. Get feature importance
        importance = model.get_feature_importance()
        
        # Verify all steps completed
        assert eval_results['auc_roc'] > 0.5
        assert cv_results is not None
        assert importance is not None


@pytest.mark.integration
class TestPrivacyPreservingPipeline:
    """Integration tests for privacy-preserving pipeline."""
    
    def test_dp_model_pipeline(self, binary_classification_data_split):
        """Test differential privacy model pipeline."""
        from src.models.differential_privacy import DPGradientBoosting
        from src.evaluation.metrics import CVDMetrics
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        # Train DP model
        model = DPGradientBoosting(epsilon=2.0)
        model.fit(X_train, y_train)
        
        # Predict and evaluate
        y_proba = model.predict_proba(X_test)
        if y_proba.ndim > 1:
            y_proba = y_proba[:, 1]
        
        metrics = CVDMetrics()
        results = metrics.calculate_all_metrics(y_test, y_proba)
        
        assert 'auc_roc' in results
    
    def test_federated_learning_pipeline(self, binary_classification_data_split):
        """Test federated learning pipeline."""
        from src.models.federated_learning import FederatedLearning
        from src.evaluation.metrics import CVDMetrics
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        # Train FL model
        model = FederatedLearning(n_clients=3, rounds=5)
        model.fit(X_train, y_train)
        
        # Predict and evaluate
        y_proba = model.predict_proba(X_test)
        if y_proba.ndim > 1:
            y_proba = y_proba[:, 1]
        
        metrics = CVDMetrics()
        results = metrics.calculate_all_metrics(y_test, y_proba)
        
        assert 'auc_roc' in results
    
    def test_privacy_utility_comparison(self, binary_classification_data_split):
        """Test privacy-utility tradeoff comparison."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.models.differential_privacy import DPGradientBoosting
        from sklearn.metrics import roc_auc_score
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        # Standard model
        std_model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'max_depth': 3
        })
        std_model.fit(X_train, y_train)
        std_proba = std_model.predict_proba(X_test)[:, 1]
        std_auc = roc_auc_score(y_test, std_proba)
        
        # DP model
        dp_model = DPGradientBoosting(epsilon=2.0)
        dp_model.fit(X_train, y_train)
        dp_proba = dp_model.predict_proba(X_test)
        if dp_proba.ndim > 1:
            dp_proba = dp_proba[:, 1]
        dp_auc = roc_auc_score(y_test, dp_proba)
        
        # DP model should have some utility (not completely random)
        assert dp_auc > 0.45
        
        # Standard model should generally be better
        # (allow some variance)
        assert std_auc >= dp_auc - 0.15


@pytest.mark.integration
class TestCausalInferencePipeline:
    """Integration tests for causal inference pipeline."""
    
    def test_scm_to_intervention_pipeline(self):
        """Test SCM to intervention analysis pipeline."""
        from src.counterfactual.structural_causal_model import (
            create_cvd_causal_dag, StructuralCausalModel
        )
        
        # Create DAG
        dag = create_cvd_causal_dag()
        
        # Create SCM
        scm = StructuralCausalModel(dag)
        
        # Create synthetic data
        np.random.seed(42)
        n = 500
        data = pd.DataFrame({
            'age': np.random.randint(40, 70, n),
            'smoking': np.random.choice([0, 1], n),
            'diet_quality': np.random.normal(60, 15, n),
            'physical_activity': np.random.normal(100, 50, n),
            'cvd_outcome': np.random.choice([0, 1], n)
        })
        
        # Fit SCM
        scm.fit(data)
        
        # Compute ATE
        if 'diet_quality' in dag.nodes:
            ate = scm.compute_ate('diet_quality', 'cvd_outcome', (40, 80))
            assert 'ate' in ate
    
    def test_causal_model_to_counterfactual(self, binary_classification_data):
        """Test causal model to counterfactual simulation."""
        from src.counterfactual.causal_model import CausalModel
        
        X, y = binary_classification_data
        treatment = (X[:, 0] > 0).astype(int)
        
        # Fit causal model
        model = CausalModel()
        model.fit(X, treatment, y)
        
        # Estimate effects
        ate = model.estimate_ate()
        
        assert ate is not None


@pytest.mark.integration
class TestSurvivalAnalysisPipeline:
    """Integration tests for survival analysis pipeline."""
    
    def test_survival_data_to_model(self, survival_data):
        """Test survival data to Cox model pipeline."""
        from src.models.survival_analysis import CoxProportionalHazards
        from sklearn.model_selection import train_test_split
        
        train_data, test_data = train_test_split(
            survival_data, test_size=0.2, random_state=42
        )
        
        # Fit Cox model
        cox = CoxProportionalHazards(penalizer=0.1)
        cox.fit(train_data)
        
        # Evaluate
        metrics = cox.evaluate(test_data)
        
        assert 'concordance_index' in metrics
        assert metrics['concordance_index'] > 0.4


@pytest.mark.integration
class TestClinicalComparisonPipeline:
    """Integration tests for clinical risk score comparison."""
    
    def test_ml_vs_clinical_scores(self, cvd_clinical_data):
        """Test ML model vs clinical risk scores comparison."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.models.clinical_risk_scores import FraminghamRiskScore, RiskScoreComparison
        from sklearn.model_selection import train_test_split
        
        # Prepare data
        feature_cols = ['age', 'sex', 'total_cholesterol', 'hdl_cholesterol', 
                       'systolic_bp', 'smoker', 'bp_treatment']
        X = cvd_clinical_data[feature_cols].values
        y = cvd_clinical_data['cvd_outcome'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train ML model
        ml_model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'max_depth': 3
        })
        ml_model.fit(X_train, y_train)
        ml_proba = ml_model.predict_proba(X_test)[:, 1]
        
        # Calculate Framingham scores
        framingham = FraminghamRiskScore()
        test_df = pd.DataFrame(X_test, columns=feature_cols)
        fram_proba = framingham.calculate_risk_batch(test_df)
        
        # Compare
        comparator = RiskScoreComparison()
        nri = comparator.calculate_nri(y_test, fram_proba, ml_proba)
        
        assert nri is not None


@pytest.mark.integration
@pytest.mark.slow
class TestFullPipelineWithSyntheticData:
    """Full pipeline test with synthetic data generation."""
    
    def test_synthetic_data_full_pipeline(self, temp_dir):
        """Test complete pipeline from synthetic data generation."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        from src.features.transaction_features import TransactionFeatureExtractor
        from src.features.wearable_features import WearableFeatureExtractor
        from src.models.gradient_boosting import GradientBoostingModel
        from src.evaluation.metrics import CVDMetrics
        
        # 1. Generate synthetic data
        generator = SyntheticDataGenerator(n_users=200, random_seed=42)
        data = generator.generate_all()
        
        profiles = data['profiles']
        transactions = data['transactions']
        wearables = data['wearables']
        
        # 2. Extract features
        tx_extractor = TransactionFeatureExtractor()
        tx_features = tx_extractor.extract_features(transactions)
        
        wear_extractor = WearableFeatureExtractor()
        wear_features = wear_extractor.extract_features(wearables)
        
        # 3. Merge features
        features = profiles.merge(tx_features, on='user_id', how='left')
        features = features.merge(wear_features, on='user_id', how='left')
        
        # 4. Prepare for modeling
        target_col = 'cvd_risk' if 'cvd_risk' in features.columns else features.columns[-1]
        
        # Create binary target if needed
        if features[target_col].dtype == float:
            y = (features[target_col] > features[target_col].median()).astype(int)
        else:
            y = features[target_col].values
        
        feature_cols = [c for c in features.columns 
                       if c not in ['user_id', target_col, 'cvd_risk'] 
                       and features[c].dtype in [np.float64, np.int64]]
        
        X = features[feature_cols].fillna(0).values
        
        # 5. Train-test split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # 6. Train model
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'max_depth': 3
        })
        model.fit(X_train, y_train)
        
        # 7. Evaluate
        y_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = CVDMetrics()
        results = metrics.calculate_all_metrics(y_test, y_proba)
        
        # Verify pipeline completed successfully
        assert results['auc_roc'] > 0.5


@pytest.mark.integration
class TestModelSaveLoad:
    """Tests for model serialization."""
    
    def test_save_load_model(self, binary_classification_data_split, temp_dir):
        """Test saving and loading model."""
        from src.models.gradient_boosting import GradientBoostingModel
        import pickle
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        # Train model
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'max_depth': 3
        })
        model.fit(X_train, y_train)
        
        # Get predictions before save
        proba_before = model.predict_proba(X_test)[:, 1]
        
        # Save model
        model_path = temp_dir / "model.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        # Load model
        with open(model_path, 'rb') as f:
            loaded_model = pickle.load(f)
        
        # Get predictions after load
        proba_after = loaded_model.predict_proba(X_test)[:, 1]
        
        # Should be identical
        np.testing.assert_array_almost_equal(proba_before, proba_after)


@pytest.mark.integration
class TestResultsReproducibility:
    """Tests for results reproducibility."""
    
    def test_reproducible_training(self, binary_classification_data):
        """Test that training is reproducible with same seed."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        X, y = binary_classification_data
        
        # Train twice with same seed
        model1 = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'random_state': 42
        })
        model1.fit(X, y)
        proba1 = model1.predict_proba(X)[:, 1]
        
        model2 = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'random_state': 42
        })
        model2.fit(X, y)
        proba2 = model2.predict_proba(X)[:, 1]
        
        # Should be identical
        np.testing.assert_array_almost_equal(proba1, proba2)
    
    def test_different_seeds_different_results(self, binary_classification_data):
        """Test that different seeds produce different results."""
        from src.models.gradient_boosting import GradientBoostingModel
        
        X, y = binary_classification_data
        
        model1 = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'random_state': 42
        })
        model1.fit(X, y)
        proba1 = model1.predict_proba(X)[:, 1]
        
        model2 = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'random_state': 123
        })
        model2.fit(X, y)
        proba2 = model2.predict_proba(X)[:, 1]
        
        # Should be different (at least slightly)
        assert not np.allclose(proba1, proba2)
