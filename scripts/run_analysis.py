#!/usr/bin/env python3
"""
Main analysis pipeline for CVD risk prediction.
Runs complete analysis including model training, evaluation, and counterfactual simulation.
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
from src.models.gradient_boosting import GradientBoostingModel, EnsembleModel
from src.models.differential_privacy import DPModel, DPGradientBoosting
from src.models.federated_learning import FederatedLearning
from src.counterfactual.simulator import CounterfactualSimulator, run_counterfactual_analysis
from src.counterfactual.interventions import InterventionLibrary, LIFESTYLE_BUNDLE
from src.evaluation.metrics import CVDMetrics
from src.evaluation.validation import ModelValidator

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_or_generate_data(data_dir: Path) -> dict:
    """Load existing data or generate synthetic data."""
    
    synthetic_dir = data_dir / "synthetic"
    
    if (synthetic_dir / "profiles.csv").exists():
        logger.info("Loading existing synthetic data...")
        profiles = pd.read_csv(synthetic_dir / "profiles.csv")
        transactions = pd.read_csv(synthetic_dir / "transactions.csv")
        wearables = pd.read_csv(synthetic_dir / "wearables.csv")
    else:
        logger.info("Generating synthetic data...")
        generator = SyntheticDataGenerator(random_seed=42)
        dataset = generator.generate_complete_dataset(n_participants=2000, days=180)
        generator.save_dataset(dataset, str(synthetic_dir))
        
        profiles = dataset['profiles']
        transactions = dataset['transactions']
        wearables = dataset['wearables']
    
    return {
        'profiles': profiles,
        'transactions': transactions,
        'wearables': wearables
    }


def run_hypothesis_tests(results: dict) -> dict:
    """
    Test the main hypotheses of the study.
    
    Hypotheses:
    1. Retail transaction patterns correlate with CVD risk
    2. Wearable metrics improve prediction over clinical features alone
    3. Privacy-preserving methods maintain prediction performance
    4. Counterfactual simulations identify effective interventions
    """
    
    hypothesis_results = {}
    
    # Hypothesis 1: Transaction patterns correlate with CVD risk
    if 'feature_importance' in results:
        transaction_features = [
            f for f in results['feature_importance']['feature'].tolist()
            if any(x in f.lower() for x in ['spending', 'transaction', 'health_score'])
        ]
        
        if transaction_features:
            trans_importance = results['feature_importance'][
                results['feature_importance']['feature'].isin(transaction_features)
            ]['importance'].sum()
            
            total_importance = results['feature_importance']['importance'].sum()
            trans_contribution = trans_importance / total_importance if total_importance > 0 else 0
            
            hypothesis_results['h1_transaction_correlation'] = {
                'supported': trans_contribution > 0.05,
                'transaction_feature_contribution': trans_contribution,
                'n_transaction_features': len(transaction_features),
                'conclusion': (
                    "SUPPORTED: Transaction patterns contribute significantly to CVD risk prediction"
                    if trans_contribution > 0.05 else
                    "NOT SUPPORTED: Transaction patterns show weak contribution"
                )
            }
    
    # Hypothesis 2: Wearable metrics improve prediction
    if 'model_comparison' in results:
        comparison = results['model_comparison']
        
        # Compare full model vs clinical-only (if available)
        if 'full_model_auc' in comparison and 'clinical_only_auc' in comparison:
            improvement = comparison['full_model_auc'] - comparison['clinical_only_auc']
            
            hypothesis_results['h2_wearable_improvement'] = {
                'supported': improvement > 0.02,
                'auc_improvement': improvement,
                'full_model_auc': comparison['full_model_auc'],
                'clinical_only_auc': comparison['clinical_only_auc'],
                'conclusion': (
                    f"SUPPORTED: Wearable metrics improve AUC by {improvement:.3f}"
                    if improvement > 0.02 else
                    "NOT SUPPORTED: Marginal improvement from wearable metrics"
                )
            }
    
    # Hypothesis 3: Privacy-preserving methods maintain performance
    if 'privacy_comparison' in results:
        priv = results['privacy_comparison']
        
        if 'standard_auc' in priv and 'dp_auc' in priv:
            performance_drop = priv['standard_auc'] - priv['dp_auc']
            
            hypothesis_results['h3_privacy_preservation'] = {
                'supported': performance_drop < 0.05,
                'performance_drop': performance_drop,
                'standard_auc': priv['standard_auc'],
                'dp_auc': priv['dp_auc'],
                'epsilon': priv.get('epsilon', 'N/A'),
                'conclusion': (
                    f"SUPPORTED: Privacy-preserving model maintains performance (drop: {performance_drop:.3f})"
                    if performance_drop < 0.05 else
                    f"PARTIALLY SUPPORTED: Some performance trade-off for privacy (drop: {performance_drop:.3f})"
                )
            }
    
    # Hypothesis 4: Counterfactual simulations identify effective interventions
    if 'counterfactual_results' in results:
        cf = results['counterfactual_results']
        
        if 'all_interventions' in cf and len(cf['all_interventions']) > 0:
            effective_interventions = cf['all_interventions'][
                cf['all_interventions']['absolute_risk_reduction'] > 0.01
            ]
            
            hypothesis_results['h4_counterfactual_interventions'] = {
                'supported': len(effective_interventions) >= 3,
                'n_effective_interventions': len(effective_interventions),
                'top_intervention': (
                    cf['all_interventions'].iloc[0]['intervention']
                    if len(cf['all_interventions']) > 0 else 'N/A'
                ),
                'max_risk_reduction': (
                    cf['all_interventions']['absolute_risk_reduction'].max()
                    if len(cf['all_interventions']) > 0 else 0
                ),
                'conclusion': (
                    f"SUPPORTED: Identified {len(effective_interventions)} effective interventions"
                    if len(effective_interventions) >= 3 else
                    "NOT SUPPORTED: Few effective interventions identified"
                )
            }
    
    return hypothesis_results


def main():
    """Run complete analysis pipeline."""
    
    print("=" * 70)
    print("CVD Risk Prediction Analysis Pipeline")
    print("Privacy-Preserving ML with Counterfactual Behavior Simulation")
    print("=" * 70)
    
    start_time = datetime.now()
    results = {}
    
    # Setup directories
    data_dir = project_root / "data"
    results_dir = project_root / "results"
    models_dir = project_root / "models"
    
    results_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    
    # =========================================================================
    # STEP 1: Load Data
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 1: Loading Data")
    print("=" * 70)
    
    data = load_or_generate_data(data_dir)
    
    print(f"  Profiles: {len(data['profiles'])} participants")
    print(f"  Transactions: {len(data['transactions'])} records")
    print(f"  Wearables: {len(data['wearables'])} records")
    print(f"  CVD prevalence: {data['profiles']['cvd_outcome'].mean():.2%}")
    
    # =========================================================================
    # STEP 2: Feature Engineering
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: Feature Engineering")
    print("=" * 70)
    
    X, y, feature_names, features_df = create_modeling_dataset(
        data['profiles'],
        data['transactions'],
        data['wearables'],
        target_col='cvd_outcome'
    )
    
    print(f"  Total features: {len(feature_names)}")
    print(f"  Samples: {len(y)}")
    print(f"  Positive class: {y.sum()} ({y.mean():.2%})")
    
    # Train/test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"  Train set: {len(y_train)} samples")
    print(f"  Test set: {len(y_test)} samples")
    
    # =========================================================================
    # STEP 3: Model Training
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 3: Model Training")
    print("=" * 70)
    
    # 3.1 Standard Gradient Boosting
    print("\n[3.1] Training XGBoost Model...")
    xgb_model = GradientBoostingModel(model_type='xgboost')
    xgb_model.fit(X_train, y_train)
    xgb_model.set_feature_names(feature_names)
    
    xgb_metrics = xgb_model.evaluate(X_test, y_test)
    print(f"  XGBoost Test AUC: {xgb_metrics['auc_roc']:.4f}")
    
    # Save feature importance
    importance_df = xgb_model.get_feature_importance()
    if importance_df is not None:
        results['feature_importance'] = importance_df
        print(f"\n  Top 10 Features:")
        for _, row in importance_df.head(10).iterrows():
            print(f"    - {row['feature']}: {row['importance']:.4f}")
    
    # 3.2 Differential Privacy Model
    print("\n[3.2] Training Differentially Private Model...")
    dp_model = DPGradientBoosting(epsilon=2.0)
    dp_model.fit(X_train, y_train)
    
    dp_metrics = dp_model.evaluate(X_test, y_test)
    print(f"  DP Model Test AUC: {dp_metrics['auc_roc']:.4f}")
    print(f"  Privacy budget (ε): 2.0")
    
    results['privacy_comparison'] = {
        'standard_auc': xgb_metrics['auc_roc'],
        'dp_auc': dp_metrics['auc_roc'],
        'epsilon': 2.0
    }
    
    # 3.3 Federated Learning
    print("\n[3.3] Training Federated Learning Model...")
    fl_model = FederatedLearning(
        n_clients=5,
        rounds=20,
        fraction_fit=0.6,
        local_epochs=3
    )
    fl_model.fit(X_train, y_train, X_test, y_test, partition_type='iid')
    
    fl_metrics = fl_model.evaluate(X_test, y_test)
    print(f"  Federated Model Test AUC: {fl_metrics['auc_roc']:.4f}")
    
    # =========================================================================
    # STEP 4: Model Validation
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: Model Validation")
    print("=" * 70)
    
    validator = ModelValidator()
    
    # Cross-validation
    print("\n[4.1] Cross-Validation...")
    cv_results = validator.cross_validate(
        GradientBoostingModel(model_type='xgboost'),
        X, y, n_folds=5
    )
    print(f"  CV AUC: {cv_results['summary']['auc_roc_mean']:.4f} ± {cv_results['summary']['auc_roc_std']:.4f}")
    
    # Calibration
    print("\n[4.2] Calibration Analysis...")
    cal_results = validator.calibration_validation(xgb_model.model, X_test, y_test)
    print(f"  Brier Score: {cal_results['metrics']['brier_score']:.4f}")
    print(f"  ECE: {cal_results['metrics']['ece']:.4f}")
    
    results['model_comparison'] = {
        'full_model_auc': xgb_metrics['auc_roc'],
        'cv_auc_mean': cv_results['summary']['auc_roc_mean'],
        'cv_auc_std': cv_results['summary']['auc_roc_std']
    }
    
    # =========================================================================
    # STEP 5: Counterfactual Analysis
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 5: Counterfactual Analysis")
    print("=" * 70)
    
    print("\n[5.1] Simulating Behavioral Interventions...")
    cf_results = run_counterfactual_analysis(xgb_model.model, X_test, feature_names)
    
    results['counterfactual_results'] = cf_results
    
    if len(cf_results['all_interventions']) > 0:
        print("\n  Intervention Effects (sorted by impact):")
        for _, row in cf_results['all_interventions'].head(10).iterrows():
            print(f"    - {row['intervention']}: "
                  f"ARR={row['absolute_risk_reduction']:.4f}, "
                  f"RRR={row['relative_risk_reduction']:.2%}")
    
    # =========================================================================
    # STEP 6: Hypothesis Testing
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 6: Hypothesis Testing")
    print("=" * 70)
    
    hypothesis_results = run_hypothesis_tests(results)
    
    for h_name, h_result in hypothesis_results.items():
        print(f"\n{h_name}:")
        print(f"  {h_result['conclusion']}")
    
    results['hypothesis_tests'] = hypothesis_results
    
    # =========================================================================
    # STEP 7: Save Results
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 7: Saving Results")
    print("=" * 70)
    
    # Save model
    xgb_model.save(str(models_dir / "xgboost_model.joblib"))
    print(f"  Model saved to {models_dir / 'xgboost_model.joblib'}")
    
    # Save feature importance
    if importance_df is not None:
        importance_df.to_csv(results_dir / "feature_importance.csv", index=False)
        print(f"  Feature importance saved to {results_dir / 'feature_importance.csv'}")
    
    # Save intervention results
    if len(cf_results['all_interventions']) > 0:
        cf_results['all_interventions'].to_csv(
            results_dir / "intervention_effects.csv", index=False
        )
        print(f"  Intervention effects saved to {results_dir / 'intervention_effects.csv'}")
    
    # Save summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'n_samples': len(y),
        'n_features': len(feature_names),
        'cvd_prevalence': float(y.mean()),
        'xgboost_auc': float(xgb_metrics['auc_roc']),
        'dp_model_auc': float(dp_metrics['auc_roc']),
        'federated_auc': float(fl_metrics['auc_roc']),
        'cv_auc_mean': float(cv_results['summary']['auc_roc_mean']),
        'hypothesis_results': {
            k: {kk: str(vv) if not isinstance(vv, (int, float, bool)) else vv 
                for kk, vv in v.items()}
            for k, v in hypothesis_results.items()
        }
    }
    
    with open(results_dir / "analysis_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary saved to {results_dir / 'analysis_summary.json'}")
    
    # =========================================================================
    # Final Summary
    # =========================================================================
    elapsed = datetime.now() - start_time
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nElapsed time: {elapsed}")
    print(f"\nKey Results:")
    print(f"  - XGBoost AUC-ROC: {xgb_metrics['auc_roc']:.4f}")
    print(f"  - DP Model AUC-ROC: {dp_metrics['auc_roc']:.4f} (ε=2.0)")
    print(f"  - Federated AUC-ROC: {fl_metrics['auc_roc']:.4f}")
    print(f"  - Cross-validation AUC: {cv_results['summary']['auc_roc_mean']:.4f} ± {cv_results['summary']['auc_roc_std']:.4f}")
    
    print(f"\nHypothesis Summary:")
    for h_name, h_result in hypothesis_results.items():
        status = "✓" if h_result['supported'] else "✗"
        print(f"  {status} {h_name}: {'SUPPORTED' if h_result['supported'] else 'NOT SUPPORTED'}")
    
    print(f"\nResults saved to: {results_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
