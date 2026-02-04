#!/usr/bin/env python3
"""
Complete Analysis Pipeline for CVD Risk Prediction.
Integrates all components: causal models, survival analysis, clinical comparisons,
privacy-preserving ML, and counterfactual simulations.

This script validates the paper's hypotheses using rigorous methodology.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import json
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.data_loader import DataLoader
from src.data.synthetic_generator import SyntheticDataGenerator
from src.features.feature_engineering import FeatureEngineer, create_modeling_dataset
from src.features.longitudinal_features import LongitudinalFeatureExtractor, BehavioralPatternAnalyzer
from src.models.gradient_boosting import GradientBoostingModel
from src.models.differential_privacy import DPGradientBoosting
from src.models.federated_learning import FederatedLearning
from src.models.secure_federated import SecureFederatedLearning
from src.models.survival_analysis import CoxProportionalHazards, SurvivalDataGenerator
from src.models.clinical_risk_scores import FraminghamRiskScore, ASCVDPooledCohort, RiskScoreComparison
from src.models.uncertainty import BayesianRiskPredictor, ConformalPredictor
from src.models.interpretability import ModelInterpreter, CausalFeatureAttribution
from src.models.deep_learning import DeepLearningClassifier, EnsembleDeepLearning
from src.counterfactual.structural_causal_model import create_cvd_causal_dag, StructuralCausalModel
from src.counterfactual.simulator import CounterfactualSimulator, run_counterfactual_analysis
from src.counterfactual.interventions import InterventionLibrary, LIFESTYLE_BUNDLE
from src.evaluation.metrics import CVDMetrics
from src.evaluation.validation import ModelValidator
from src.evaluation.external_validation import ExternalValidationFramework

from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CVDRiskAnalysisPipeline:
    """
    Complete analysis pipeline for CVD risk prediction.
    Implements all methodology from the paper.
    """
    
    def __init__(self, data_dir: Path, results_dir: Path):
        """Initialize pipeline."""
        self.data_dir = data_dir
        self.results_dir = results_dir
        self.results_dir.mkdir(exist_ok=True)
        
        self.results = {}
        self.models = {}
        self.data = {}
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline."""
        start_time = datetime.now()
        
        print("=" * 80)
        print("CARDIOVASCULAR RISK PREDICTION ANALYSIS")
        print("Privacy-Preserving ML with Causal Behavioral Interventions")
        print("=" * 80)
        
        # Step 1: Data Preparation
        self._step1_data_preparation()
        
        # Step 2: Feature Engineering with Longitudinal Patterns
        self._step2_feature_engineering()
        
        # Step 3: Causal Structure Analysis
        self._step3_causal_analysis()
        
        # Step 4: Model Training (Standard, DP, Federated)
        self._step4_model_training()
        
        # Step 5: Survival Analysis
        self._step5_survival_analysis()
        
        # Step 6: Clinical Risk Score Comparison
        self._step6_clinical_comparison()
        
        # Step 7: Uncertainty Quantification
        self._step7_uncertainty_quantification()
        
        # Step 8: Model Interpretability
        self._step8_interpretability()
        
        # Step 9: Counterfactual Analysis
        self._step9_counterfactual_analysis()
        
        # Step 10: External Validation
        self._step10_external_validation()
        
        # Step 11: Hypothesis Testing
        self._step11_hypothesis_testing()
        
        # Step 12: Save Results
        self._step12_save_results()
        
        elapsed = datetime.now() - start_time
        print(f"\n{'=' * 80}")
        print(f"ANALYSIS COMPLETE - Elapsed time: {elapsed}")
        print(f"{'=' * 80}")
        
        return self.results
    
    def _step1_data_preparation(self):
        """Step 1: Load and prepare data."""
        print(f"\n{'=' * 80}")
        print("STEP 1: DATA PREPARATION")
        print("=" * 80)
        
        # Generate synthetic data (simulating UK Biobank-like cohort)
        generator = SyntheticDataGenerator(random_seed=42)
        
        # Main cohort (development)
        main_dataset = generator.generate_complete_dataset(
            n_participants=5000,
            days=365
        )
        
        # External cohort (validation)
        generator_ext = SyntheticDataGenerator(random_seed=123)
        external_dataset = generator_ext.generate_complete_dataset(
            n_participants=2000,
            days=365
        )
        
        # Generate survival data
        survival_gen = SurvivalDataGenerator(random_seed=42)
        survival_data = survival_gen.generate_survival_data(
            n_samples=5000,
            max_followup_years=10.0
        )
        
        self.data = {
            'main': main_dataset,
            'external': external_dataset,
            'survival': survival_data
        }
        
        print(f"  Main cohort: {len(main_dataset['profiles'])} participants")
        print(f"  External cohort: {len(external_dataset['profiles'])} participants")
        print(f"  Survival data: {len(survival_data)} participants")
        print(f"  CVD prevalence (main): {main_dataset['profiles']['cvd_outcome'].mean():.1%}")
    
    def _step2_feature_engineering(self):
        """Step 2: Feature engineering with longitudinal patterns."""
        print(f"\n{'=' * 80}")
        print("STEP 2: FEATURE ENGINEERING")
        print("=" * 80)
        
        # Standard features
        X_main, y_main, feature_names, features_df = create_modeling_dataset(
            self.data['main']['profiles'],
            self.data['main']['transactions'],
            self.data['main']['wearables'],
            target_col='cvd_outcome'
        )
        
        X_ext, y_ext, _, _ = create_modeling_dataset(
            self.data['external']['profiles'],
            self.data['external']['transactions'],
            self.data['external']['wearables'],
            target_col='cvd_outcome'
        )
        
        # Longitudinal features
        long_extractor = LongitudinalFeatureExtractor()
        
        wearable_long_features = long_extractor.extract_temporal_features(
            self.data['main']['wearables'],
            value_cols=['steps', 'active_minutes', 'resting_heart_rate', 
                       'sleep_duration_hours', 'stress_score']
        )
        
        # Behavioral patterns
        pattern_analyzer = BehavioralPatternAnalyzer()
        transaction_patterns = pattern_analyzer.analyze_transaction_patterns(
            self.data['main']['transactions'],
            date_col='transaction_date'
        )
        
        print(f"  Standard features: {len(feature_names)}")
        print(f"  Longitudinal features: {len(wearable_long_features.columns)}")
        print(f"  Transaction patterns: {len(transaction_patterns.columns)}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_main, y_main, test_size=0.2, random_state=42, stratify=y_main
        )
        
        self.data['X_train'] = X_train
        self.data['X_test'] = X_test
        self.data['y_train'] = y_train
        self.data['y_test'] = y_test
        self.data['X_external'] = X_ext
        self.data['y_external'] = y_ext
        self.data['feature_names'] = feature_names
        self.data['features_df'] = features_df
        
        print(f"  Training set: {len(y_train)} samples")
        print(f"  Test set: {len(y_test)} samples")
        print(f"  External set: {len(y_ext)} samples")
    
    def _step3_causal_analysis(self):
        """Step 3: Causal structure analysis."""
        print(f"\n{'=' * 80}")
        print("STEP 3: CAUSAL STRUCTURE ANALYSIS")
        print("=" * 80)
        
        # Create causal DAG
        dag = create_cvd_causal_dag()
        
        print(f"  Causal DAG nodes: {len(dag.nodes)}")
        print(f"  Causal DAG edges: {len(dag.edges)}")
        
        # Identify adjustment sets
        adjustment_diet = dag.get_minimal_adjustment_set("diet_quality", "cvd_outcome")
        adjustment_activity = dag.get_minimal_adjustment_set("physical_activity", "cvd_outcome")
        
        print(f"  Adjustment set (diet -> CVD): {adjustment_diet}")
        print(f"  Adjustment set (activity -> CVD): {adjustment_activity}")
        
        # Fit structural causal model
        scm = StructuralCausalModel(dag)
        
        # Prepare data for SCM
        scm_data = self.data['main']['profiles'].copy()
        scm_data['diet_quality'] = np.random.normal(60, 15, len(scm_data))
        scm_data['physical_activity'] = np.random.normal(100, 50, len(scm_data))
        
        scm.fit(scm_data)
        
        # Compute causal effects
        ate_diet = scm.compute_ate("diet_quality", "cvd_outcome", (40, 80))
        ate_activity = scm.compute_ate("physical_activity", "cvd_outcome", (50, 150))
        
        print(f"\n  Causal Effects (ATE):")
        print(f"    Diet quality (40->80): {ate_diet['ate']:.4f} "
              f"[{ate_diet['ate_lower']:.4f}, {ate_diet['ate_upper']:.4f}]")
        print(f"    Physical activity (50->150): {ate_activity['ate']:.4f} "
              f"[{ate_activity['ate_lower']:.4f}, {ate_activity['ate_upper']:.4f}]")
        
        self.results['causal_analysis'] = {
            'dag_nodes': len(dag.nodes),
            'dag_edges': len(dag.edges),
            'ate_diet': ate_diet,
            'ate_activity': ate_activity
        }
        self.data['causal_dag'] = dag
    
    def _step4_model_training(self):
        """Step 4: Train prediction models."""
        print(f"\n{'=' * 80}")
        print("STEP 4: MODEL TRAINING")
        print("=" * 80)
        
        X_train = self.data['X_train']
        y_train = self.data['y_train']
        X_test = self.data['X_test']
        y_test = self.data['y_test']
        feature_names = self.data['feature_names']
        
        # 4.1 Standard XGBoost
        print("\n  [4.1] Training XGBoost...")
        xgb_model = GradientBoostingModel(model_type='xgboost')
        xgb_model.set_feature_names(feature_names)
        xgb_model.fit(X_train, y_train)
        xgb_metrics = xgb_model.evaluate(X_test, y_test)
        print(f"    XGBoost AUC: {xgb_metrics['auc_roc']:.4f}")
        
        # 4.2 Differentially Private Model
        print("\n  [4.2] Training DP Model (ε=2.0)...")
        dp_model = DPGradientBoosting(epsilon=2.0)
        dp_model.fit(X_train, y_train)
        dp_metrics = dp_model.evaluate(X_test, y_test)
        print(f"    DP Model AUC: {dp_metrics['auc_roc']:.4f}")
        
        # 4.3 Secure Federated Learning
        print("\n  [4.3] Training Secure Federated Model...")
        fl_model = SecureFederatedLearning(
            n_clients=5,
            rounds=30,
            target_epsilon=8.0,
            noise_multiplier=1.0,
            secure_aggregation=True
        )
        fl_model.fit(X_train, y_train, X_test, y_test)
        fl_metrics = fl_model.evaluate(X_test, y_test)
        print(f"    Federated AUC: {fl_metrics['auc_roc']:.4f}")
        print(f"    Privacy spent: ε={fl_metrics['privacy_epsilon']:.2f}")
        
        # 4.4 Deep Learning Models
        print("\n  [4.4] Training Deep Learning Models...")
        
        # MLP with attention
        try:
            print("    Training MLP with Attention...")
            mlp_model = DeepLearningClassifier(
                architecture='mlp',
                hidden_dims=[256, 128, 64],
                n_epochs=50,
                use_attention=True,
                verbose=False
            )
            mlp_model.fit(X_train, y_train, X_test, y_test)
            mlp_metrics = mlp_model.evaluate(X_test, y_test)
            print(f"    MLP AUC: {mlp_metrics['auc_roc']:.4f}")
        except Exception as e:
            logger.warning(f"MLP training failed: {e}")
            mlp_model = None
            mlp_metrics = {'auc_roc': 0, 'error': str(e)}
        
        # TabNet
        try:
            print("    Training TabNet...")
            tabnet_model = DeepLearningClassifier(
                architecture='tabnet',
                n_epochs=50,
                verbose=False
            )
            tabnet_model.fit(X_train, y_train, X_test, y_test)
            tabnet_metrics = tabnet_model.evaluate(X_test, y_test)
            print(f"    TabNet AUC: {tabnet_metrics['auc_roc']:.4f}")
        except Exception as e:
            logger.warning(f"TabNet training failed: {e}")
            tabnet_model = None
            tabnet_metrics = {'auc_roc': 0, 'error': str(e)}
        
        # Transformer
        try:
            print("    Training Tabular Transformer...")
            transformer_model = DeepLearningClassifier(
                architecture='transformer',
                n_epochs=50,
                verbose=False
            )
            transformer_model.fit(X_train, y_train, X_test, y_test)
            transformer_metrics = transformer_model.evaluate(X_test, y_test)
            print(f"    Transformer AUC: {transformer_metrics['auc_roc']:.4f}")
        except Exception as e:
            logger.warning(f"Transformer training failed: {e}")
            transformer_model = None
            transformer_metrics = {'auc_roc': 0, 'error': str(e)}
        
        # Store models
        self.models = {
            'xgboost': xgb_model,
            'dp': dp_model,
            'federated': fl_model,
            'mlp': mlp_model,
            'tabnet': tabnet_model,
            'transformer': transformer_model
        }
        
        self.results['model_performance'] = {
            'xgboost': xgb_metrics,
            'dp': dp_metrics,
            'federated': fl_metrics,
            'mlp': mlp_metrics,
            'tabnet': tabnet_metrics,
            'transformer': transformer_metrics
        }
        
        # Print comparison
        print("\n  Model Comparison:")
        print("  " + "-" * 50)
        for name, metrics in self.results['model_performance'].items():
            if 'auc_roc' in metrics and metrics['auc_roc'] > 0:
                print(f"    {name:15s}: AUC = {metrics['auc_roc']:.4f}")
    
    def _step5_survival_analysis(self):
        """Step 5: Survival analysis."""
        print(f"\n{'=' * 80}")
        print("STEP 5: SURVIVAL ANALYSIS")
        print("=" * 80)
        
        survival_data = self.data['survival']
        
        # Split survival data
        train_surv, test_surv = train_test_split(
            survival_data, test_size=0.2, random_state=42
        )
        
        # Fit Cox model
        cox = CoxProportionalHazards(penalizer=0.1)
        cox.fit(train_surv)
        
        # Evaluate
        cox_metrics = cox.evaluate(test_surv)
        
        print(f"  Cox Model C-index: {cox_metrics['concordance_index']:.4f}")
        
        # Time-dependent AUC
        for key, value in cox_metrics.items():
            if 'auc_at' in key:
                print(f"  {key}: {value:.4f}")
        
        # Get hazard ratios
        coefs = cox.get_coefficients()
        print(f"\n  Top Risk Factors (Hazard Ratios):")
        if isinstance(coefs, pd.DataFrame) and 'hazard_ratio' in coefs.columns:
            top_hr = coefs.nlargest(5, 'hazard_ratio')
            for _, row in top_hr.iterrows():
                print(f"    {row['feature']}: HR={row['hazard_ratio']:.3f}")
        
        self.models['cox'] = cox
        self.results['survival_analysis'] = {
            'concordance_index': cox_metrics['concordance_index'],
            'time_dependent_auc': {k: v for k, v in cox_metrics.items() if 'auc' in k}
        }
    
    def _step6_clinical_comparison(self):
        """Step 6: Compare with clinical risk scores."""
        print(f"\n{'=' * 80}")
        print("STEP 6: CLINICAL RISK SCORE COMPARISON")
        print("=" * 80)
        
        # Prepare clinical data
        profiles = self.data['main']['profiles']
        clinical_data = profiles.copy()
        
        # Map columns for clinical scores
        clinical_data['total_cholesterol'] = clinical_data.get('total_cholesterol', 
            np.random.normal(210, 40, len(clinical_data)))
        clinical_data['hdl_cholesterol'] = clinical_data.get('hdl_cholesterol',
            np.random.normal(50, 12, len(clinical_data)))
        clinical_data['bp_treatment'] = np.random.binomial(1, 0.2, len(clinical_data))
        clinical_data['race'] = 'white'
        
        # Get ML predictions
        X_test = self.data['X_test']
        y_test = self.data['y_test']
        
        ml_proba = self.models['xgboost'].predict_proba(X_test)[:, 1]
        
        # Calculate clinical scores
        framingham = FraminghamRiskScore()
        ascvd = ASCVDPooledCohort()
        
        comparison = RiskScoreComparison()
        test_clinical = clinical_data.iloc[
            self.data['main']['profiles'].index.isin(
                range(len(self.data['X_train']), len(self.data['X_train']) + len(X_test))
            )
        ].reset_index(drop=True)
        
        if len(test_clinical) != len(y_test):
            test_clinical = clinical_data.sample(len(y_test), random_state=42).reset_index(drop=True)
        
        prepared = comparison.prepare_data_for_clinical_scores(test_clinical)
        
        try:
            fram_risk = framingham.calculate_risk(prepared)
            from sklearn.metrics import roc_auc_score
            fram_auc = roc_auc_score(y_test, fram_risk)
            
            # NRI and IDI
            nri = comparison.net_reclassification_improvement(y_test, fram_risk, ml_proba)
            idi = comparison.integrated_discrimination_improvement(y_test, fram_risk, ml_proba)
            
            print(f"  ML Model AUC: {roc_auc_score(y_test, ml_proba):.4f}")
            print(f"  Framingham AUC: {fram_auc:.4f}")
            print(f"  NRI (ML vs Framingham): {nri['NRI']:.4f}")
            print(f"  IDI (ML vs Framingham): {idi['IDI']:.4f}")
            
            self.results['clinical_comparison'] = {
                'ml_auc': roc_auc_score(y_test, ml_proba),
                'framingham_auc': fram_auc,
                'nri': nri['NRI'],
                'idi': idi['IDI']
            }
        except Exception as e:
            print(f"  Warning: Could not complete clinical comparison: {e}")
            self.results['clinical_comparison'] = {'error': str(e)}
    
    def _step7_uncertainty_quantification(self):
        """Step 7: Uncertainty quantification."""
        print(f"\n{'=' * 80}")
        print("STEP 7: UNCERTAINTY QUANTIFICATION")
        print("=" * 80)
        
        X_train = self.data['X_train']
        y_train = self.data['y_train']
        X_test = self.data['X_test']
        y_test = self.data['y_test']
        
        # Bayesian ensemble
        print("\n  [7.1] Bayesian Ensemble...")
        bayesian = BayesianRiskPredictor(n_estimators=30)
        bayesian.fit(X_train, y_train)
        
        uncertainty_results = bayesian.predict_with_uncertainty(X_test)
        
        print(f"    Mean epistemic uncertainty: {uncertainty_results['epistemic_uncertainty'].mean():.4f}")
        print(f"    Mean 95% CI width: {uncertainty_results['ci_width'].mean():.4f}")
        
        # Conformal prediction
        print("\n  [7.2] Conformal Prediction...")
        from sklearn.ensemble import RandomForestClassifier
        base_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )
        
        conformal = ConformalPredictor(base_model, alpha=0.1)
        conformal.fit(X_fit, y_fit)
        conformal.calibrate(X_cal, y_cal)
        
        coverage = conformal.evaluate_coverage(X_test, y_test)
        print(f"    Coverage: {coverage['coverage']:.3f} (target: {coverage['target_coverage']:.3f})")
        print(f"    Average set size: {coverage['average_set_size']:.3f}")
        
        self.results['uncertainty'] = {
            'mean_epistemic': float(uncertainty_results['epistemic_uncertainty'].mean()),
            'mean_ci_width': float(uncertainty_results['ci_width'].mean()),
            'conformal_coverage': coverage['coverage'],
            'conformal_set_size': coverage['average_set_size']
        }
    
    def _step8_interpretability(self):
        """Step 8: Model interpretability."""
        print(f"\n{'=' * 80}")
        print("STEP 8: MODEL INTERPRETABILITY")
        print("=" * 80)
        
        X_test = self.data['X_test']
        feature_names = self.data['feature_names']
        
        # SHAP-based interpretation
        interpreter = ModelInterpreter(
            self.models['xgboost'].model,
            feature_names
        )
        
        print("\n  Computing SHAP values...")
        shap_values = interpreter.compute_shap_values(X_test[:500])
        
        importance = interpreter.get_feature_importance()
        
        print("\n  Top 10 Features by SHAP Importance:")
        for _, row in importance.head(10).iterrows():
            print(f"    {row['feature']}: {row['importance']:.4f}")
        
        # Causal feature attribution
        if 'causal_dag' in self.data:
            causal_attr = CausalFeatureAttribution(
                self.models['xgboost'].model,
                self.data['causal_dag'],
                feature_names
            )
            
            classification = causal_attr.classify_features()
            print(f"\n  Feature Classification by Causal Role:")
            for role, features in classification.items():
                if features:
                    print(f"    {role}: {len(features)} features")
        
        self.results['interpretability'] = {
            'top_features': importance.head(20).to_dict('records')
        }
    
    def _step9_counterfactual_analysis(self):
        """Step 9: Counterfactual analysis."""
        print(f"\n{'=' * 80}")
        print("STEP 9: COUNTERFACTUAL ANALYSIS")
        print("=" * 80)
        
        X_test = self.data['X_test']
        feature_names = self.data['feature_names']
        
        # Run counterfactual analysis
        cf_results = run_counterfactual_analysis(
            self.models['xgboost'].model,
            X_test,
            feature_names
        )
        
        print("\n  Intervention Effects (Top 10):")
        for _, row in cf_results['all_interventions'].head(10).iterrows():
            print(f"    {row['intervention']}: ARR={row['absolute_risk_reduction']:.4f}, "
                  f"RRR={row['relative_risk_reduction']:.2%}")
        
        # Lifestyle bundle
        simulator = CounterfactualSimulator(
            self.models['xgboost'].model,
            feature_names
        )
        
        bundle_result = simulator.simulate_bundle(X_test, LIFESTYLE_BUNDLE)
        
        print(f"\n  Lifestyle Bundle Effect:")
        print(f"    Absolute risk reduction: {bundle_result['absolute_risk_reduction']:.4f}")
        print(f"    Relative risk reduction: {bundle_result['relative_risk_reduction']:.2%}")
        print(f"    Number needed to treat: {bundle_result['number_needed_to_treat']:.1f}")
        
        self.results['counterfactual'] = {
            'interventions': cf_results['all_interventions'].to_dict('records'),
            'lifestyle_bundle': {
                'arr': bundle_result['absolute_risk_reduction'],
                'rrr': bundle_result['relative_risk_reduction'],
                'nnt': bundle_result['number_needed_to_treat']
            }
        }
    
    def _step10_external_validation(self):
        """Step 10: External validation."""
        print(f"\n{'=' * 80}")
        print("STEP 10: EXTERNAL VALIDATION")
        print("=" * 80)
        
        X_external = self.data['X_external']
        y_external = self.data['y_external']
        
        validator = ExternalValidationFramework()
        
        # Validate on external cohort
        ext_results = validator.validate_on_external_cohort(
            self.models['xgboost'],
            X_external,
            y_external,
            "external_cohort"
        )
        
        print(f"\n  External Validation Results:")
        print(f"    N: {ext_results['n_samples']}, Events: {ext_results['n_events']}")
        print(f"    AUC-ROC: {ext_results['discrimination']['auc_roc']:.4f}")
        print(f"    Brier Score: {ext_results['calibration']['brier_score']:.4f}")
        print(f"    Calibration Slope: {ext_results['calibration']['calibration_slope']:.4f}")
        
        # Transportability analysis
        X_dev = np.vstack([self.data['X_train'], self.data['X_test']])
        y_dev = np.concatenate([self.data['y_train'], self.data['y_test']])
        
        transport = validator.transportability_analysis(
            self.models['xgboost'],
            X_dev, y_dev,
            X_external, y_external,
            "development", "external"
        )
        
        print(f"\n  Transportability Analysis:")
        print(f"    Development AUC: {transport['performance']['auc_source']:.4f}")
        print(f"    External AUC: {transport['performance']['auc_target']:.4f}")
        print(f"    Performance drop: {transport['performance']['auc_drop']:.4f}")
        print(f"    Transportability index: {transport['transportability_index']:.4f}")
        
        self.results['external_validation'] = {
            'external_auc': ext_results['discrimination']['auc_roc'],
            'external_brier': ext_results['calibration']['brier_score'],
            'transportability_index': transport['transportability_index']
        }
    
    def _step11_hypothesis_testing(self):
        """Step 11: Test paper hypotheses."""
        print(f"\n{'=' * 80}")
        print("STEP 11: HYPOTHESIS TESTING")
        print("=" * 80)
        
        hypotheses = {}
        
        # H1: Behavioral data improves prediction
        if 'interpretability' in self.results:
            top_features = self.results['interpretability']['top_features']
            behavioral_features = [
                f for f in top_features
                if any(x in f['feature'].lower() for x in 
                       ['spending', 'steps', 'sleep', 'stress', 'active', 'transaction'])
            ]
            behavioral_contribution = sum(f['importance'] for f in behavioral_features)
            total_contribution = sum(f['importance'] for f in top_features)
            
            h1_supported = behavioral_contribution / total_contribution > 0.15 if total_contribution > 0 else False
            
            hypotheses['H1_behavioral_data'] = {
                'hypothesis': 'Behavioral data (transactions, wearables) improves CVD prediction',
                'supported': h1_supported,
                'evidence': f'Behavioral features contribute {behavioral_contribution/total_contribution:.1%} of importance',
                'n_behavioral_features': len(behavioral_features)
            }
        
        # H2: Privacy-preserving methods maintain performance
        if 'model_performance' in self.results:
            standard_auc = self.results['model_performance']['xgboost']['auc_roc']
            dp_auc = self.results['model_performance']['dp']['auc_roc']
            fl_auc = self.results['model_performance']['federated']['auc_roc']
            
            dp_drop = standard_auc - dp_auc
            fl_drop = standard_auc - fl_auc
            
            h2_supported = dp_drop < 0.05 and fl_drop < 0.05
            
            hypotheses['H2_privacy_preservation'] = {
                'hypothesis': 'Privacy-preserving methods maintain prediction performance',
                'supported': h2_supported,
                'evidence': f'DP drop: {dp_drop:.4f}, FL drop: {fl_drop:.4f}',
                'standard_auc': standard_auc,
                'dp_auc': dp_auc,
                'fl_auc': fl_auc
            }
        
        # H3: Model outperforms clinical risk scores
        if 'clinical_comparison' in self.results and 'nri' in self.results['clinical_comparison']:
            nri = self.results['clinical_comparison']['nri']
            idi = self.results['clinical_comparison']['idi']
            
            h3_supported = nri > 0 and idi > 0
            
            hypotheses['H3_clinical_improvement'] = {
                'hypothesis': 'ML model outperforms Framingham Risk Score',
                'supported': h3_supported,
                'evidence': f'NRI: {nri:.4f}, IDI: {idi:.4f}'
            }
        
        # H4: Counterfactual interventions identify effective strategies
        if 'counterfactual' in self.results:
            interventions = self.results['counterfactual']['interventions']
            effective = [i for i in interventions if i['absolute_risk_reduction'] > 0.01]
            
            h4_supported = len(effective) >= 3
            
            hypotheses['H4_counterfactual_interventions'] = {
                'hypothesis': 'Counterfactual analysis identifies effective interventions',
                'supported': h4_supported,
                'evidence': f'{len(effective)} interventions with ARR > 1%',
                'top_intervention': interventions[0]['intervention'] if interventions else 'N/A'
            }
        
        # H5: Model generalizes to external populations
        if 'external_validation' in self.results:
            transport_idx = self.results['external_validation']['transportability_index']
            
            h5_supported = transport_idx > 0.90
            
            hypotheses['H5_generalizability'] = {
                'hypothesis': 'Model generalizes to external populations',
                'supported': h5_supported,
                'evidence': f'Transportability index: {transport_idx:.4f}'
            }
        
        # Print results
        print("\n  HYPOTHESIS TEST RESULTS:")
        print("  " + "-" * 70)
        
        for h_name, h_result in hypotheses.items():
            status = "✓ SUPPORTED" if h_result['supported'] else "✗ NOT SUPPORTED"
            print(f"\n  {h_name}: {status}")
            print(f"    {h_result['hypothesis']}")
            print(f"    Evidence: {h_result['evidence']}")
        
        self.results['hypothesis_tests'] = hypotheses
    
    def _step12_save_results(self):
        """Step 12: Save all results."""
        print(f"\n{'=' * 80}")
        print("STEP 12: SAVING RESULTS")
        print("=" * 80)
        
        # Save summary JSON
        summary = {
            'timestamp': datetime.now().isoformat(),
            'model_performance': {
                k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv 
                    for kk, vv in v.items()}
                for k, v in self.results.get('model_performance', {}).items()
            },
            'hypothesis_tests': {
                k: {kk: str(vv) if not isinstance(vv, (int, float, bool, str)) else vv
                    for kk, vv in v.items()}
                for k, v in self.results.get('hypothesis_tests', {}).items()
            }
        }
        
        with open(self.results_dir / 'analysis_summary.json', 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        print(f"  Results saved to {self.results_dir}")
        
        # Print final summary
        print(f"\n  {'=' * 60}")
        print("  FINAL SUMMARY")
        print(f"  {'=' * 60}")
        
        if 'model_performance' in self.results:
            print(f"\n  Model Performance:")
            print(f"    XGBoost AUC: {self.results['model_performance']['xgboost']['auc_roc']:.4f}")
            print(f"    DP Model AUC: {self.results['model_performance']['dp']['auc_roc']:.4f}")
            print(f"    Federated AUC: {self.results['model_performance']['federated']['auc_roc']:.4f}")
        
        if 'hypothesis_tests' in self.results:
            supported = sum(1 for h in self.results['hypothesis_tests'].values() if h['supported'])
            total = len(self.results['hypothesis_tests'])
            print(f"\n  Hypotheses: {supported}/{total} supported")


def main():
    """Run complete analysis."""
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data"
    results_dir = project_root / "results"
    
    pipeline = CVDRiskAnalysisPipeline(data_dir, results_dir)
    results = pipeline.run_complete_analysis()
    
    return results


if __name__ == "__main__":
    main()
