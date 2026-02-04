"""
Tests for new modules: SHAP, temporal validation, model persistence,
hyperparameter tuning, ablation study, and sensitivity analysis.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import tempfile
import os


@pytest.fixture
def sample_data():
    """Generate sample data for testing."""
    np.random.seed(42)
    n = 500
    n_features = 20
    
    X = np.random.randn(n, n_features)
    # Create some signal
    y = (X[:, 0] + X[:, 1] * 0.5 + np.random.randn(n) * 0.5 > 0).astype(int)
    
    feature_names = [f'feature_{i}' for i in range(n_features)]
    
    return X, y, feature_names


@pytest.fixture
def trained_model(sample_data):
    """Get a trained model."""
    X, y, _ = sample_data
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    return model


class TestTemporalValidation:
    """Tests for temporal validation module."""
    
    def test_temporal_splitter(self, sample_data):
        """Test temporal train/test splitting."""
        from src.evaluation.temporal_validation import TemporalSplitter
        
        X, y, _ = sample_data
        splitter = TemporalSplitter(n_splits=3)
        
        splits = list(splitter.split(X, y))
        
        assert len(splits) == 3
        for train_idx, test_idx in splits:
            assert len(train_idx) > 0
            assert len(test_idx) > 0
            # Train indices should come before test indices
            assert train_idx.max() < test_idx.min()
    
    def test_rolling_window_validator(self, sample_data):
        """Test rolling window validation."""
        from src.evaluation.temporal_validation import RollingWindowValidator
        
        X, y, _ = sample_data
        validator = RollingWindowValidator(min_train_samples=100, min_test_samples=50)
        
        splits = list(validator.split(X, y))
        
        assert len(splits) > 0
        for train_idx, test_idx in splits:
            assert len(train_idx) >= 100
            assert len(test_idx) >= 50
    
    def test_temporal_validator(self, sample_data):
        """Test temporal cross-validation."""
        from src.evaluation.temporal_validation import TemporalValidator
        
        X, y, _ = sample_data
        model = LogisticRegression(random_state=42)
        
        validator = TemporalValidator(model)
        results = validator.temporal_cross_validate(X, y, n_splits=3)
        
        assert isinstance(results, pd.DataFrame)
        assert 'auc_roc' in results.columns
        assert len(results) == 3
    
    def test_temporal_train_test_split(self, sample_data):
        """Test temporal train/test split function."""
        from src.evaluation.temporal_validation import temporal_train_test_split
        
        X, y, _ = sample_data
        time_index = np.arange(len(X))
        
        X_train, X_test, y_train, y_test = temporal_train_test_split(
            X, y, time_index, test_size=0.2
        )
        
        assert len(X_train) + len(X_test) == len(X)
        assert len(X_test) == int(len(X) * 0.2)


class TestModelPersistence:
    """Tests for model persistence module."""
    
    def test_save_load_sklearn_model(self, trained_model):
        """Test saving and loading sklearn model."""
        from src.models.model_persistence import ModelPersistence, ModelMetadata
        
        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = ModelPersistence(base_dir=tmpdir)
            
            # Create metadata
            metadata = ModelMetadata(
                model_name="test_rf",
                model_type="sklearn",
                version="1.0.0"
            )
            metadata.set_performance({'auc': 0.85})
            
            # Save
            save_path = persistence.save(
                trained_model, 
                "test_rf", 
                metadata,
                overwrite=True
            )
            
            assert save_path.exists()
            
            # Load
            loaded_model, loaded_metadata = persistence.load("test_rf")
            
            assert loaded_model is not None
            assert loaded_metadata.model_name == "test_rf"
            assert loaded_metadata.performance_metrics['auc'] == 0.85
    
    def test_list_models(self, trained_model):
        """Test listing saved models."""
        from src.models.model_persistence import ModelPersistence
        
        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = ModelPersistence(base_dir=tmpdir)
            
            persistence.save(trained_model, "model_1", overwrite=True)
            persistence.save(trained_model, "model_2", overwrite=True)
            
            models = persistence.list_models()
            
            assert len(models) == 2
    
    def test_model_metadata(self):
        """Test model metadata creation."""
        from src.models.model_persistence import ModelMetadata
        
        metadata = ModelMetadata(
            model_name="test",
            model_type="sklearn",
            version="1.0.0",
            description="Test model"
        )
        
        metadata.set_training_info(n_samples=1000, n_features=20)
        metadata.set_performance({'auc': 0.9, 'brier': 0.1})
        metadata.set_hyperparameters({'n_estimators': 100})
        
        data = metadata.to_dict()
        
        assert data['model_name'] == "test"
        assert data['training_info']['n_samples'] == 1000
        assert data['performance_metrics']['auc'] == 0.9


class TestHyperparameterTuning:
    """Tests for hyperparameter tuning module."""
    
    def test_hyperparameter_space(self):
        """Test hyperparameter space definitions."""
        from src.models.hyperparameter_tuning import HyperparameterSpace
        
        xgb_space = HyperparameterSpace.get_xgboost_space()
        assert 'n_estimators' in xgb_space
        assert 'learning_rate' in xgb_space
        
        rf_space = HyperparameterSpace.get_random_forest_space()
        assert 'n_estimators' in rf_space
        assert 'max_depth' in rf_space
    
    def test_grid_search_optimizer(self, sample_data):
        """Test grid search optimization."""
        from src.models.hyperparameter_tuning import GridSearchOptimizer
        
        X, y, _ = sample_data
        
        param_grid = {
            'n_estimators': [10, 20],
            'max_depth': [3, 5]
        }
        
        optimizer = GridSearchOptimizer(
            model_class=RandomForestClassifier,
            param_grid=param_grid,
            cv=3
        )
        
        results = optimizer.optimize(X, y)
        
        assert 'best_params' in results
        assert 'best_score' in results
        assert results['best_params']['n_estimators'] in [10, 20]
    
    def test_hyperparameter_tuner(self, sample_data):
        """Test unified hyperparameter tuner."""
        from src.models.hyperparameter_tuning import HyperparameterTuner
        
        X, y, _ = sample_data
        
        tuner = HyperparameterTuner(
            model_type='rf',
            method='grid',  # Use grid for faster testing
            cv=3
        )
        
        results = tuner.tune(X, y)
        
        assert 'best_params' in results
        best_model = tuner.get_best_model()
        assert best_model is not None


class TestAblationStudy:
    """Tests for ablation study module."""
    
    @pytest.fixture
    def feature_data(self):
        """Generate data with named features."""
        np.random.seed(42)
        n = 300
        
        # Create features matching group definitions
        data = {
            'age': np.random.normal(55, 10, n),
            'sex': np.random.binomial(1, 0.5, n),
            'bmi': np.random.normal(27, 5, n),
            'systolic_bp': np.random.normal(130, 20, n),
            'total_cholesterol': np.random.normal(200, 40, n),
            'hdl_cholesterol': np.random.normal(50, 15, n),
            'smoking_status': np.random.binomial(1, 0.2, n),
            'daily_steps': np.random.normal(8000, 3000, n),
            'healthy_food_ratio': np.random.beta(5, 5, n)
        }
        
        df = pd.DataFrame(data)
        X = df.values
        feature_names = list(df.columns)
        
        # Create target correlated with features
        y = ((df['age'] > 55) & (df['bmi'] > 27) | (df['smoking_status'] == 1)).astype(int)
        
        return X, y.values, feature_names
    
    def test_ablation_study_init(self, feature_data):
        """Test ablation study initialization."""
        from src.evaluation.ablation_study import AblationStudy
        
        X, y, feature_names = feature_data
        model = LogisticRegression(random_state=42)
        
        study = AblationStudy(model, feature_names)
        
        assert len(study.available_groups) > 0
    
    def test_run_full_ablation(self, feature_data):
        """Test full ablation study."""
        from src.evaluation.ablation_study import AblationStudy
        
        X, y, feature_names = feature_data
        model = LogisticRegression(random_state=42, max_iter=1000)
        
        study = AblationStudy(model, feature_names, cv=3)
        results = study.run_full_ablation(X, y)
        
        assert isinstance(results, pd.DataFrame)
        assert 'description' in results.columns
        assert 'auc_roc' in results.columns
        assert len(results) > 0
    
    def test_behavioral_vs_traditional(self, feature_data):
        """Test behavioral vs traditional comparison."""
        from src.evaluation.ablation_study import AblationStudy
        
        X, y, feature_names = feature_data
        model = LogisticRegression(random_state=42, max_iter=1000)
        
        study = AblationStudy(model, feature_names, cv=3)
        results = study.run_behavioral_vs_traditional(X, y)
        
        assert 'traditional_only' in results
        assert 'behavioral_only' in results
        assert 'combined' in results
    
    def test_feature_group_definition(self):
        """Test feature group definitions."""
        from src.evaluation.ablation_study import FeatureGroupDefinition
        
        all_groups = FeatureGroupDefinition.get_all_groups()
        assert 'demographic' in all_groups
        assert 'clinical' in all_groups
        assert 'transaction' in all_groups
        
        behavioral = FeatureGroupDefinition.get_behavioral_groups()
        assert 'transaction' in behavioral
        assert 'wearable' in behavioral


class TestSensitivityAnalysis:
    """Tests for sensitivity analysis module."""
    
    def test_missing_data_analysis(self, sample_data):
        """Test missing data sensitivity analysis."""
        from src.evaluation.sensitivity_analysis import MissingDataAnalysis
        
        X, y, _ = sample_data
        model = LogisticRegression(random_state=42)
        
        analyzer = MissingDataAnalysis(model, cv=3)
        results = analyzer.analyze_missing_completely_at_random(
            X, y, missing_rates=[0.0, 0.1, 0.2]
        )
        
        assert isinstance(results, pd.DataFrame)
        assert 'missing_rate' in results.columns
        assert 'auc_mean' in results.columns
        assert len(results) == 3
    
    def test_outlier_sensitivity(self, sample_data):
        """Test outlier sensitivity analysis."""
        from src.evaluation.sensitivity_analysis import OutlierSensitivity
        
        X, y, _ = sample_data
        model = LogisticRegression(random_state=42)
        
        analyzer = OutlierSensitivity(model, cv=3)
        results = analyzer.analyze_outlier_injection(
            X, y, outlier_rates=[0.0, 0.05]
        )
        
        assert isinstance(results, pd.DataFrame)
        assert 'outlier_rate' in results.columns
    
    def test_feature_perturbation(self, sample_data):
        """Test feature perturbation analysis."""
        from src.evaluation.sensitivity_analysis import FeaturePerturbation
        
        X, y, feature_names = sample_data
        model = LogisticRegression(random_state=42)
        
        analyzer = FeaturePerturbation(model, feature_names, cv=3)
        results = analyzer.analyze_noise_sensitivity(
            X, y, noise_levels=[0.0, 0.1]
        )
        
        assert isinstance(results, pd.DataFrame)
        assert 'noise_level' in results.columns
    
    def test_label_noise_sensitivity(self, sample_data):
        """Test label noise sensitivity analysis."""
        from src.evaluation.sensitivity_analysis import LabelNoiseSensitivity
        
        X, y, _ = sample_data
        model = LogisticRegression(random_state=42)
        
        analyzer = LabelNoiseSensitivity(model, cv=3)
        results = analyzer.analyze_label_noise(
            X, y, noise_rates=[0.0, 0.05]
        )
        
        assert isinstance(results, pd.DataFrame)
        assert 'noise_rate' in results.columns
    
    def test_sample_size_sensitivity(self, sample_data):
        """Test sample size sensitivity (learning curve)."""
        from src.evaluation.sensitivity_analysis import SampleSizeSensitivity
        
        X, y, _ = sample_data
        model = LogisticRegression(random_state=42)
        
        analyzer = SampleSizeSensitivity(model, cv=3)
        results = analyzer.analyze_learning_curve(
            X, y, train_sizes=[0.3, 0.5, 1.0]
        )
        
        assert isinstance(results, pd.DataFrame)
        assert 'train_size' in results.columns
        assert 'val_auc_mean' in results.columns
    
    def test_sensitivity_analyzer(self, sample_data):
        """Test comprehensive sensitivity analyzer."""
        from src.evaluation.sensitivity_analysis import SensitivityAnalyzer
        
        X, y, feature_names = sample_data
        # Use smaller subset for faster testing
        X, y = X[:200], y[:200]
        
        model = LogisticRegression(random_state=42)
        
        analyzer = SensitivityAnalyzer(model, feature_names, cv=3)
        
        # Test individual components
        missing_results = analyzer.missing_analyzer.analyze_missing_completely_at_random(
            X, y, missing_rates=[0.0, 0.1]
        )
        assert len(missing_results) == 2


class TestSHAPExplainer:
    """Tests for SHAP explainer module."""
    
    def test_shap_explainer_init(self, trained_model, sample_data):
        """Test SHAP explainer initialization."""
        pytest.importorskip("shap")
        from src.models.shap_explainer import SHAPExplainer
        
        X, y, feature_names = sample_data
        
        explainer = SHAPExplainer(
            model=trained_model,
            model_type='tree',
            feature_names=feature_names
        )
        
        assert explainer.model is not None
        assert explainer.feature_names == feature_names
    
    def test_shap_fit_and_importance(self, trained_model, sample_data):
        """Test SHAP fitting and feature importance."""
        pytest.importorskip("shap")
        from src.models.shap_explainer import SHAPExplainer
        
        X, y, feature_names = sample_data
        X_sample = X[:100]  # Use subset for speed
        
        explainer = SHAPExplainer(
            model=trained_model,
            model_type='tree',
            feature_names=feature_names
        )
        
        explainer.fit(X_sample, X_sample)
        
        importance = explainer.get_feature_importance()
        
        assert isinstance(importance, pd.DataFrame)
        assert 'feature' in importance.columns
        assert 'importance' in importance.columns
        assert len(importance) == len(feature_names)
    
    def test_local_explanation(self, trained_model, sample_data):
        """Test local SHAP explanation."""
        pytest.importorskip("shap")
        from src.models.shap_explainer import SHAPExplainer
        
        X, y, feature_names = sample_data
        X_sample = X[:50]
        
        explainer = SHAPExplainer(
            model=trained_model,
            model_type='tree',
            feature_names=feature_names
        )
        
        explainer.fit(X_sample, X_sample)
        
        local_exp = explainer.get_local_explanation(idx=0)
        
        assert 'sample_idx' in local_exp
        assert 'contributions' in local_exp
        assert len(local_exp['contributions']) == len(feature_names)
    
    def test_explain_model_function(self, trained_model, sample_data):
        """Test convenience explain_model function."""
        pytest.importorskip("shap")
        from src.models.shap_explainer import explain_model
        
        X, y, feature_names = sample_data
        X_train, X_test = X[:300], X[300:350]
        
        explainer, importance_df = explain_model(
            model=trained_model,
            X_train=X_train,
            X_test=X_test,
            feature_names=feature_names,
            model_type='tree'
        )
        
        assert explainer is not None
        assert isinstance(importance_df, pd.DataFrame)
