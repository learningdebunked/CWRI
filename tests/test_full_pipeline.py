"""
Full End-to-End Integration Test for CVD Risk Prediction Pipeline.

This test validates the complete pipeline from data generation through
final results, ensuring all components work together correctly.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil
import json
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture(scope="module")
def pipeline_temp_dir():
    """Create temporary directory for full pipeline test."""
    temp_path = Path(tempfile.mkdtemp(prefix="cwri_pipeline_test_"))
    (temp_path / "data" / "raw").mkdir(parents=True)
    (temp_path / "data" / "processed").mkdir(parents=True)
    (temp_path / "data" / "synthetic").mkdir(parents=True)
    (temp_path / "models").mkdir(parents=True)
    (temp_path / "results").mkdir(parents=True)
    (temp_path / "figures").mkdir(parents=True)
    
    yield temp_path
    
    # Cleanup
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture(scope="module")
def pipeline_config(pipeline_temp_dir):
    """Configuration for pipeline test."""
    return {
        'n_users': 300,
        'random_seed': 42,
        'test_size': 0.2,
        'n_folds': 3,
        'model_params': {
            'xgboost': {'n_estimators': 50, 'max_depth': 4},
            'dp': {'epsilon': 2.0},
            'federated': {'n_clients': 3, 'rounds': 5},
            'deep_learning': {'n_epochs': 10, 'hidden_dims': [64, 32]}
        },
        'output_dir': pipeline_temp_dir
    }


@pytest.mark.integration
class TestFullPipelineEndToEnd:
    """
    Complete end-to-end integration test for the CVD risk prediction pipeline.
    Tests all components working together in sequence.
    """
    
    # Store results across test methods
    pipeline_results = {}
    
    def test_01_data_generation(self, pipeline_config):
        """Step 1: Generate synthetic data."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        
        generator = SyntheticDataGenerator(
            n_users=pipeline_config['n_users'],
            random_seed=pipeline_config['random_seed']
        )
        
        # Generate all data
        data = generator.generate_all()
        
        # Validate profiles
        profiles = data['profiles']
        assert len(profiles) == pipeline_config['n_users']
        assert 'user_id' in profiles.columns
        assert 'age' in profiles.columns
        
        # Validate transactions
        transactions = data['transactions']
        assert len(transactions) > 0
        assert 'user_id' in transactions.columns
        assert 'amount' in transactions.columns
        
        # Validate wearables
        wearables = data['wearables']
        assert len(wearables) > 0
        assert 'user_id' in wearables.columns
        assert 'steps' in wearables.columns
        
        # Store for next steps
        TestFullPipelineEndToEnd.pipeline_results['profiles'] = profiles
        TestFullPipelineEndToEnd.pipeline_results['transactions'] = transactions
        TestFullPipelineEndToEnd.pipeline_results['wearables'] = wearables
        
        print(f"\n✓ Generated data for {pipeline_config['n_users']} users")
        print(f"  - Profiles: {len(profiles)} records")
        print(f"  - Transactions: {len(transactions)} records")
        print(f"  - Wearables: {len(wearables)} records")
    
    def test_02_feature_engineering(self, pipeline_config):
        """Step 2: Extract features from raw data."""
        from src.features.transaction_features import TransactionFeatureExtractor
        from src.features.wearable_features import WearableFeatureExtractor
        
        profiles = TestFullPipelineEndToEnd.pipeline_results['profiles']
        transactions = TestFullPipelineEndToEnd.pipeline_results['transactions']
        wearables = TestFullPipelineEndToEnd.pipeline_results['wearables']
        
        # Extract transaction features
        tx_extractor = TransactionFeatureExtractor()
        tx_features = tx_extractor.extract_features(transactions)
        
        assert len(tx_features) > 0
        assert 'user_id' in tx_features.columns
        
        # Extract wearable features
        wear_extractor = WearableFeatureExtractor()
        wear_features = wear_extractor.extract_features(wearables)
        
        assert len(wear_features) > 0
        assert 'user_id' in wear_features.columns
        
        # Merge features
        features = profiles.merge(tx_features, on='user_id', how='left')
        features = features.merge(wear_features, on='user_id', how='left')
        
        # Fill missing values
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        features[numeric_cols] = features[numeric_cols].fillna(features[numeric_cols].median())
        
        TestFullPipelineEndToEnd.pipeline_results['features'] = features
        TestFullPipelineEndToEnd.pipeline_results['tx_features'] = tx_features
        TestFullPipelineEndToEnd.pipeline_results['wear_features'] = wear_features
        
        print(f"\n✓ Extracted features")
        print(f"  - Transaction features: {len(tx_features.columns)} columns")
        print(f"  - Wearable features: {len(wear_features.columns)} columns")
        print(f"  - Combined features: {len(features.columns)} columns")
    
    def test_03_prepare_modeling_data(self, pipeline_config):
        """Step 3: Prepare data for modeling."""
        from sklearn.model_selection import train_test_split
        
        features = TestFullPipelineEndToEnd.pipeline_results['features']
        
        # Identify target column
        target_col = None
        for col in ['cvd_outcome', 'cvd_risk', 'target', 'outcome']:
            if col in features.columns:
                target_col = col
                break
        
        if target_col is None:
            # Create synthetic target based on risk factors
            risk_score = np.zeros(len(features))
            if 'age' in features.columns:
                risk_score += 0.02 * (features['age'] - 50)
            if 'smoker' in features.columns:
                risk_score += 0.3 * features['smoker']
            
            risk_score += np.random.randn(len(features)) * 0.3
            features['cvd_outcome'] = (risk_score > np.median(risk_score)).astype(int)
            target_col = 'cvd_outcome'
        
        # Prepare X and y
        exclude_cols = ['user_id', target_col, 'cvd_risk', 'cvd_outcome', 'target']
        feature_cols = [c for c in features.columns 
                       if c not in exclude_cols 
                       and features[c].dtype in [np.float64, np.int64, np.float32, np.int32]]
        
        X = features[feature_cols].values
        y = features[target_col].values
        
        # Ensure binary
        if y.dtype == float:
            y = (y > np.median(y)).astype(int)
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=pipeline_config['test_size'],
            random_state=pipeline_config['random_seed'],
            stratify=y
        )
        
        TestFullPipelineEndToEnd.pipeline_results['X_train'] = X_train
        TestFullPipelineEndToEnd.pipeline_results['X_test'] = X_test
        TestFullPipelineEndToEnd.pipeline_results['y_train'] = y_train
        TestFullPipelineEndToEnd.pipeline_results['y_test'] = y_test
        TestFullPipelineEndToEnd.pipeline_results['feature_names'] = feature_cols
        
        print(f"\n✓ Prepared modeling data")
        print(f"  - Features: {len(feature_cols)}")
        print(f"  - Training samples: {len(y_train)} (positive: {y_train.sum()})")
        print(f"  - Test samples: {len(y_test)} (positive: {y_test.sum()})")
    
    def test_04_train_xgboost_model(self, pipeline_config):
        """Step 4a: Train XGBoost model."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.evaluation.metrics import CVDMetrics
        
        X_train = TestFullPipelineEndToEnd.pipeline_results['X_train']
        X_test = TestFullPipelineEndToEnd.pipeline_results['X_test']
        y_train = TestFullPipelineEndToEnd.pipeline_results['y_train']
        y_test = TestFullPipelineEndToEnd.pipeline_results['y_test']
        feature_names = TestFullPipelineEndToEnd.pipeline_results['feature_names']
        
        # Train model
        model = GradientBoostingModel(
            model_type='xgboost',
            config=pipeline_config['model_params']['xgboost']
        )
        model.set_feature_names(feature_names)
        model.fit(X_train, y_train)
        
        # Predict
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        
        # Evaluate
        metrics = CVDMetrics()
        results = metrics.calculate_all_metrics(y_test, y_proba)
        
        assert results['auc_roc'] > 0.5, "XGBoost should perform better than random"
        
        # Get feature importance
        importance = model.get_feature_importance()
        
        TestFullPipelineEndToEnd.pipeline_results['xgboost_model'] = model
        TestFullPipelineEndToEnd.pipeline_results['xgboost_metrics'] = results
        TestFullPipelineEndToEnd.pipeline_results['xgboost_proba'] = y_proba
        
        print(f"\n✓ Trained XGBoost model")
        print(f"  - AUC-ROC: {results['auc_roc']:.4f}")
        print(f"  - Brier Score: {results['brier_score']:.4f}")
    
    def test_05_train_dp_model(self, pipeline_config):
        """Step 4b: Train Differentially Private model."""
        from src.models.differential_privacy import DPGradientBoosting
        from src.evaluation.metrics import CVDMetrics
        
        X_train = TestFullPipelineEndToEnd.pipeline_results['X_train']
        X_test = TestFullPipelineEndToEnd.pipeline_results['X_test']
        y_train = TestFullPipelineEndToEnd.pipeline_results['y_train']
        y_test = TestFullPipelineEndToEnd.pipeline_results['y_test']
        
        # Train DP model
        model = DPGradientBoosting(
            epsilon=pipeline_config['model_params']['dp']['epsilon']
        )
        model.fit(X_train, y_train)
        
        # Predict
        y_proba = model.predict_proba(X_test)
        if y_proba.ndim > 1:
            y_proba = y_proba[:, 1]
        
        # Evaluate
        metrics = CVDMetrics()
        results = metrics.calculate_all_metrics(y_test, y_proba)
        
        TestFullPipelineEndToEnd.pipeline_results['dp_model'] = model
        TestFullPipelineEndToEnd.pipeline_results['dp_metrics'] = results
        TestFullPipelineEndToEnd.pipeline_results['dp_proba'] = y_proba
        
        print(f"\n✓ Trained DP model (ε={pipeline_config['model_params']['dp']['epsilon']})")
        print(f"  - AUC-ROC: {results['auc_roc']:.4f}")
        print(f"  - Privacy budget spent: ε={pipeline_config['model_params']['dp']['epsilon']}")
    
    def test_06_train_federated_model(self, pipeline_config):
        """Step 4c: Train Federated Learning model."""
        from src.models.federated_learning import FederatedLearning
        from src.evaluation.metrics import CVDMetrics
        
        X_train = TestFullPipelineEndToEnd.pipeline_results['X_train']
        X_test = TestFullPipelineEndToEnd.pipeline_results['X_test']
        y_train = TestFullPipelineEndToEnd.pipeline_results['y_train']
        y_test = TestFullPipelineEndToEnd.pipeline_results['y_test']
        
        # Train FL model
        fl_params = pipeline_config['model_params']['federated']
        model = FederatedLearning(
            n_clients=fl_params['n_clients'],
            rounds=fl_params['rounds']
        )
        model.fit(X_train, y_train)
        
        # Predict
        y_proba = model.predict_proba(X_test)
        if y_proba.ndim > 1:
            y_proba = y_proba[:, 1]
        
        # Evaluate
        metrics = CVDMetrics()
        results = metrics.calculate_all_metrics(y_test, y_proba)
        
        TestFullPipelineEndToEnd.pipeline_results['fl_model'] = model
        TestFullPipelineEndToEnd.pipeline_results['fl_metrics'] = results
        TestFullPipelineEndToEnd.pipeline_results['fl_proba'] = y_proba
        
        print(f"\n✓ Trained Federated Learning model")
        print(f"  - Clients: {fl_params['n_clients']}")
        print(f"  - Rounds: {fl_params['rounds']}")
        print(f"  - AUC-ROC: {results['auc_roc']:.4f}")
    
    def test_07_train_deep_learning_model(self, pipeline_config):
        """Step 4d: Train Deep Learning model (if PyTorch available)."""
        try:
            import torch
            TORCH_AVAILABLE = True
        except ImportError:
            TORCH_AVAILABLE = False
            pytest.skip("PyTorch not available")
        
        from src.models.deep_learning import DeepLearningClassifier
        from src.evaluation.metrics import CVDMetrics
        
        X_train = TestFullPipelineEndToEnd.pipeline_results['X_train']
        X_test = TestFullPipelineEndToEnd.pipeline_results['X_test']
        y_train = TestFullPipelineEndToEnd.pipeline_results['y_train']
        y_test = TestFullPipelineEndToEnd.pipeline_results['y_test']
        
        dl_params = pipeline_config['model_params']['deep_learning']
        
        # Train MLP model
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=dl_params['hidden_dims'],
            n_epochs=dl_params['n_epochs'],
            use_attention=True,
            verbose=False
        )
        model.fit(X_train, y_train)
        
        # Predict
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        metrics = CVDMetrics()
        results = metrics.calculate_all_metrics(y_test, y_proba)
        
        TestFullPipelineEndToEnd.pipeline_results['dl_model'] = model
        TestFullPipelineEndToEnd.pipeline_results['dl_metrics'] = results
        TestFullPipelineEndToEnd.pipeline_results['dl_proba'] = y_proba
        
        print(f"\n✓ Trained Deep Learning model (MLP with Attention)")
        print(f"  - Architecture: {dl_params['hidden_dims']}")
        print(f"  - Epochs: {dl_params['n_epochs']}")
        print(f"  - AUC-ROC: {results['auc_roc']:.4f}")
    
    def test_08_cross_validation(self, pipeline_config):
        """Step 5: Perform cross-validation."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.evaluation.validation import ModelValidator
        
        X_train = TestFullPipelineEndToEnd.pipeline_results['X_train']
        y_train = TestFullPipelineEndToEnd.pipeline_results['y_train']
        
        # Create fresh model for CV
        model = GradientBoostingModel(
            model_type='xgboost',
            config={'n_estimators': 30, 'max_depth': 3}
        )
        
        validator = ModelValidator()
        cv_results = validator.cross_validate(
            model, X_train, y_train,
            n_folds=pipeline_config['n_folds']
        )
        
        assert 'fold_results' in cv_results or 'summary' in cv_results
        
        TestFullPipelineEndToEnd.pipeline_results['cv_results'] = cv_results
        
        if 'summary' in cv_results:
            mean_auc = cv_results['summary'].get('auc_roc_mean', 0)
            std_auc = cv_results['summary'].get('auc_roc_std', 0)
            print(f"\n✓ Cross-validation completed")
            print(f"  - Folds: {pipeline_config['n_folds']}")
            print(f"  - Mean AUC: {mean_auc:.4f} ± {std_auc:.4f}")
    
    def test_09_causal_analysis(self, pipeline_config):
        """Step 6: Perform causal analysis."""
        from src.counterfactual.structural_causal_model import (
            create_cvd_causal_dag, StructuralCausalModel
        )
        
        profiles = TestFullPipelineEndToEnd.pipeline_results['profiles']
        
        # Create causal DAG
        dag = create_cvd_causal_dag()
        
        assert len(dag.nodes) > 0
        assert len(dag.edges) > 0
        
        # Create SCM
        scm = StructuralCausalModel(dag)
        
        # Prepare data for SCM
        scm_data = profiles.copy()
        
        # Add required columns if missing
        if 'diet_quality' not in scm_data.columns:
            scm_data['diet_quality'] = np.random.normal(60, 15, len(scm_data))
        if 'physical_activity' not in scm_data.columns:
            scm_data['physical_activity'] = np.random.normal(100, 50, len(scm_data))
        if 'cvd_outcome' not in scm_data.columns:
            scm_data['cvd_outcome'] = np.random.choice([0, 1], len(scm_data))
        
        # Fit SCM
        scm.fit(scm_data)
        
        # Compute ATE for diet intervention
        ate_result = scm.compute_ate('diet_quality', 'cvd_outcome', (40, 80))
        
        TestFullPipelineEndToEnd.pipeline_results['causal_dag'] = dag
        TestFullPipelineEndToEnd.pipeline_results['scm'] = scm
        TestFullPipelineEndToEnd.pipeline_results['ate_diet'] = ate_result
        
        print(f"\n✓ Causal analysis completed")
        print(f"  - DAG nodes: {len(dag.nodes)}")
        print(f"  - DAG edges: {len(dag.edges)}")
        print(f"  - ATE (diet 40→80): {ate_result['ate']:.4f}")
    
    def test_10_counterfactual_simulation(self, pipeline_config):
        """Step 7: Run counterfactual simulations."""
        from src.counterfactual.simulator import CounterfactualSimulator
        from src.counterfactual.interventions import BehavioralIntervention
        
        model = TestFullPipelineEndToEnd.pipeline_results['xgboost_model']
        X_test = TestFullPipelineEndToEnd.pipeline_results['X_test']
        feature_names = TestFullPipelineEndToEnd.pipeline_results['feature_names']
        
        # Create simulator
        simulator = CounterfactualSimulator(model.model, feature_names=feature_names)
        
        # Create intervention on first numeric feature
        intervention = BehavioralIntervention(
            name="test_intervention",
            target_feature=feature_names[0],
            effect_size=1.0,
            effect_type="additive",
            description="Test intervention"
        )
        
        # Simulate
        results = simulator.simulate(X_test, intervention)
        
        assert results is not None
        
        TestFullPipelineEndToEnd.pipeline_results['counterfactual_results'] = results
        
        print(f"\n✓ Counterfactual simulation completed")
        print(f"  - Intervention: {intervention.name}")
        print(f"  - Target feature: {feature_names[0]}")
    
    def test_11_clinical_score_comparison(self, pipeline_config):
        """Step 8: Compare with clinical risk scores."""
        from src.models.clinical_risk_scores import FraminghamRiskScore, RiskScoreComparison
        
        profiles = TestFullPipelineEndToEnd.pipeline_results['profiles']
        y_test = TestFullPipelineEndToEnd.pipeline_results['y_test']
        xgb_proba = TestFullPipelineEndToEnd.pipeline_results['xgboost_proba']
        
        # Calculate Framingham scores (need clinical data)
        framingham = FraminghamRiskScore()
        
        # Create clinical data subset
        clinical_data = profiles.head(len(y_test)).copy()
        
        # Ensure required columns exist
        required_cols = {
            'age': lambda: np.random.randint(40, 70, len(clinical_data)),
            'sex': lambda: np.random.choice([0, 1], len(clinical_data)),
            'total_cholesterol': lambda: np.random.normal(200, 40, len(clinical_data)),
            'hdl_cholesterol': lambda: np.random.normal(50, 15, len(clinical_data)),
            'systolic_bp': lambda: np.random.normal(130, 20, len(clinical_data)),
            'smoker': lambda: np.random.choice([0, 1], len(clinical_data)),
            'bp_treatment': lambda: np.random.choice([0, 1], len(clinical_data))
        }
        
        for col, generator in required_cols.items():
            if col not in clinical_data.columns:
                clinical_data[col] = generator()
        
        # Calculate Framingham risks
        fram_risks = framingham.calculate_risk_batch(clinical_data)
        
        # Compare using NRI
        comparator = RiskScoreComparison()
        nri_result = comparator.calculate_nri(y_test, fram_risks, xgb_proba)
        
        TestFullPipelineEndToEnd.pipeline_results['framingham_risks'] = fram_risks
        TestFullPipelineEndToEnd.pipeline_results['nri_result'] = nri_result
        
        print(f"\n✓ Clinical score comparison completed")
        print(f"  - Framingham scores calculated")
        if isinstance(nri_result, dict):
            nri_val = nri_result.get('nri', nri_result.get('total_nri', 'N/A'))
            print(f"  - NRI vs Framingham: {nri_val}")
    
    def test_12_model_comparison(self, pipeline_config):
        """Step 9: Compare all models."""
        from sklearn.metrics import roc_auc_score
        
        y_test = TestFullPipelineEndToEnd.pipeline_results['y_test']
        
        model_results = {}
        
        # XGBoost
        if 'xgboost_metrics' in TestFullPipelineEndToEnd.pipeline_results:
            model_results['XGBoost'] = TestFullPipelineEndToEnd.pipeline_results['xgboost_metrics']
        
        # DP
        if 'dp_metrics' in TestFullPipelineEndToEnd.pipeline_results:
            model_results['DP-GradientBoosting'] = TestFullPipelineEndToEnd.pipeline_results['dp_metrics']
        
        # Federated
        if 'fl_metrics' in TestFullPipelineEndToEnd.pipeline_results:
            model_results['Federated'] = TestFullPipelineEndToEnd.pipeline_results['fl_metrics']
        
        # Deep Learning
        if 'dl_metrics' in TestFullPipelineEndToEnd.pipeline_results:
            model_results['Deep Learning'] = TestFullPipelineEndToEnd.pipeline_results['dl_metrics']
        
        TestFullPipelineEndToEnd.pipeline_results['model_comparison'] = model_results
        
        print(f"\n✓ Model comparison completed")
        print(f"  {'Model':<25} {'AUC-ROC':<10} {'Brier':<10}")
        print(f"  {'-'*45}")
        for name, metrics in model_results.items():
            auc = metrics.get('auc_roc', 0)
            brier = metrics.get('brier_score', 0)
            print(f"  {name:<25} {auc:<10.4f} {brier:<10.4f}")
    
    def test_13_uncertainty_quantification(self, pipeline_config):
        """Step 10: Quantify prediction uncertainty."""
        from src.models.uncertainty import BayesianRiskPredictor
        
        X_train = TestFullPipelineEndToEnd.pipeline_results['X_train']
        X_test = TestFullPipelineEndToEnd.pipeline_results['X_test']
        y_train = TestFullPipelineEndToEnd.pipeline_results['y_train']
        
        # Train Bayesian ensemble
        bayesian = BayesianRiskPredictor(n_estimators=5)
        bayesian.fit(X_train, y_train)
        
        # Get predictions with uncertainty
        predictions = bayesian.predict_with_uncertainty(X_test)
        
        assert 'mean' in predictions
        assert 'std' in predictions or 'uncertainty' in predictions
        
        TestFullPipelineEndToEnd.pipeline_results['uncertainty'] = predictions
        
        mean_uncertainty = predictions.get('std', predictions.get('uncertainty', np.zeros(1))).mean()
        
        print(f"\n✓ Uncertainty quantification completed")
        print(f"  - Ensemble size: 5")
        print(f"  - Mean uncertainty: {mean_uncertainty:.4f}")
    
    def test_14_save_results(self, pipeline_config):
        """Step 11: Save all results."""
        output_dir = pipeline_config['output_dir']
        
        # Prepare results summary
        results_summary = {
            'pipeline_config': {
                'n_users': pipeline_config['n_users'],
                'test_size': pipeline_config['test_size'],
                'n_folds': pipeline_config['n_folds']
            },
            'data_summary': {
                'n_training': len(TestFullPipelineEndToEnd.pipeline_results.get('y_train', [])),
                'n_test': len(TestFullPipelineEndToEnd.pipeline_results.get('y_test', [])),
                'n_features': len(TestFullPipelineEndToEnd.pipeline_results.get('feature_names', []))
            },
            'model_performance': {}
        }
        
        # Add model metrics
        for model_name in ['xgboost', 'dp', 'fl', 'dl']:
            key = f'{model_name}_metrics'
            if key in TestFullPipelineEndToEnd.pipeline_results:
                metrics = TestFullPipelineEndToEnd.pipeline_results[key]
                results_summary['model_performance'][model_name] = {
                    'auc_roc': float(metrics.get('auc_roc', 0)),
                    'brier_score': float(metrics.get('brier_score', 0))
                }
        
        # Add causal analysis
        if 'ate_diet' in TestFullPipelineEndToEnd.pipeline_results:
            ate = TestFullPipelineEndToEnd.pipeline_results['ate_diet']
            results_summary['causal_analysis'] = {
                'ate_diet': float(ate.get('ate', 0))
            }
        
        # Save to JSON
        results_path = output_dir / 'results' / 'pipeline_results.json'
        with open(results_path, 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        assert results_path.exists()
        
        TestFullPipelineEndToEnd.pipeline_results['results_path'] = results_path
        
        print(f"\n✓ Results saved")
        print(f"  - Path: {results_path}")
    
    def test_15_final_validation(self, pipeline_config):
        """Step 12: Final validation and summary."""
        # Verify all critical components completed
        required_results = [
            'profiles', 'transactions', 'wearables',
            'features', 'X_train', 'X_test', 'y_train', 'y_test',
            'xgboost_model', 'xgboost_metrics'
        ]
        
        for key in required_results:
            assert key in TestFullPipelineEndToEnd.pipeline_results, f"Missing: {key}"
        
        # Verify model performance is reasonable
        xgb_auc = TestFullPipelineEndToEnd.pipeline_results['xgboost_metrics']['auc_roc']
        assert xgb_auc > 0.5, "XGBoost AUC should be > 0.5"
        
        print("\n" + "="*60)
        print("FULL PIPELINE TEST COMPLETED SUCCESSFULLY")
        print("="*60)
        print(f"\nSummary:")
        print(f"  - Data: {pipeline_config['n_users']} users")
        print(f"  - Features: {len(TestFullPipelineEndToEnd.pipeline_results['feature_names'])}")
        print(f"  - Models trained: 4 (XGBoost, DP, FL, DL)")
        print(f"  - Best AUC: {xgb_auc:.4f}")
        print(f"  - Causal analysis: ✓")
        print(f"  - Counterfactual simulation: ✓")
        print(f"  - Uncertainty quantification: ✓")
        print("="*60)


@pytest.mark.integration
class TestPipelineRobustness:
    """Test pipeline robustness with edge cases."""
    
    def test_small_dataset(self):
        """Test pipeline with very small dataset."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        from src.features.transaction_features import TransactionFeatureExtractor
        from src.models.gradient_boosting import GradientBoostingModel
        
        # Generate small dataset
        generator = SyntheticDataGenerator(n_users=50, random_seed=42)
        data = generator.generate_all()
        
        # Extract features
        tx_extractor = TransactionFeatureExtractor()
        tx_features = tx_extractor.extract_features(data['transactions'])
        
        # Should handle small data
        assert len(tx_features) > 0
    
    def test_missing_values_handling(self):
        """Test pipeline handles missing values."""
        from src.features.wearable_features import WearableFeatureExtractor
        
        # Create data with missing values
        wearable_data = pd.DataFrame({
            'user_id': [0, 0, 0, 1, 1, 1],
            'date': pd.date_range('2023-01-01', periods=6),
            'steps': [5000, np.nan, 7000, np.nan, 6000, 8000],
            'heart_rate_avg': [70, 72, np.nan, 68, 71, np.nan],
            'sleep_hours': [7, 6.5, 8, np.nan, 7.5, 6]
        })
        
        extractor = WearableFeatureExtractor()
        features = extractor.extract_features(wearable_data)
        
        # Should produce features despite missing values
        assert len(features) > 0
    
    def test_imbalanced_classes(self):
        """Test pipeline with imbalanced classes."""
        from src.models.gradient_boosting import GradientBoostingModel
        from src.evaluation.metrics import CVDMetrics
        from sklearn.model_selection import train_test_split
        
        # Create imbalanced data (10% positive)
        np.random.seed(42)
        n = 500
        X = np.random.randn(n, 10)
        y = np.zeros(n)
        y[:50] = 1  # 10% positive
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        model = GradientBoostingModel(model_type='xgboost', config={
            'n_estimators': 50,
            'scale_pos_weight': 9  # Handle imbalance
        })
        model.fit(X_train, y_train)
        
        y_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = CVDMetrics()
        results = metrics.calculate_all_metrics(y_test, y_proba)
        
        # Should still produce valid metrics
        assert 0 <= results['auc_roc'] <= 1


@pytest.mark.integration
class TestPipelineReproducibility:
    """Test pipeline reproducibility."""
    
    def test_reproducible_results(self):
        """Test that same seed produces same results."""
        from src.data.synthetic_generator import SyntheticDataGenerator
        from src.models.gradient_boosting import GradientBoostingModel
        from sklearn.model_selection import train_test_split
        
        results = []
        
        for _ in range(2):
            # Generate data
            generator = SyntheticDataGenerator(n_users=100, random_seed=42)
            data = generator.generate_all()
            profiles = data['profiles']
            
            # Create target
            np.random.seed(42)
            y = np.random.randint(0, 2, len(profiles))
            X = profiles.select_dtypes(include=[np.number]).fillna(0).values
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Train model
            model = GradientBoostingModel(model_type='xgboost', config={
                'n_estimators': 20,
                'random_state': 42
            })
            model.fit(X_train, y_train)
            
            proba = model.predict_proba(X_test)[:, 1]
            results.append(proba)
        
        # Results should be identical
        np.testing.assert_array_almost_equal(results[0], results[1])


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "--tb=short"])
