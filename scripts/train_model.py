#!/usr/bin/env python3
"""
Model training script for CVD risk prediction.
Supports multiple model types and configurations.
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.data_loader import DataLoader
from src.data.synthetic_generator import SyntheticDataGenerator
from src.features.feature_engineering import create_modeling_dataset
from src.models.gradient_boosting import GradientBoostingModel, EnsembleModel
from src.models.differential_privacy import DPModel, DPGradientBoosting
from src.evaluation.metrics import CVDMetrics
from sklearn.model_selection import train_test_split

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train CVD risk prediction model')
    
    parser.add_argument(
        '--model', type=str, default='xgboost',
        choices=['xgboost', 'lightgbm', 'ensemble', 'dp', 'dp_gb'],
        help='Model type to train'
    )
    
    parser.add_argument(
        '--data-dir', type=str, default='data',
        help='Data directory path'
    )
    
    parser.add_argument(
        '--output-dir', type=str, default='models',
        help='Output directory for trained models'
    )
    
    parser.add_argument(
        '--test-size', type=float, default=0.2,
        help='Test set size fraction'
    )
    
    parser.add_argument(
        '--epsilon', type=float, default=2.0,
        help='Privacy budget for DP models'
    )
    
    parser.add_argument(
        '--cv-folds', type=int, default=5,
        help='Number of cross-validation folds'
    )
    
    parser.add_argument(
        '--generate-data', action='store_true',
        help='Generate synthetic data if not exists'
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    print("=" * 60)
    print("CVD Risk Prediction - Model Training")
    print("=" * 60)
    
    data_dir = project_root / args.data_dir
    output_dir = project_root / args.output_dir
    output_dir.mkdir(exist_ok=True)
    
    # Load or generate data
    synthetic_dir = data_dir / "synthetic"
    
    if (synthetic_dir / "profiles.csv").exists():
        logger.info("Loading existing data...")
        profiles = pd.read_csv(synthetic_dir / "profiles.csv")
        transactions = pd.read_csv(synthetic_dir / "transactions.csv")
        wearables = pd.read_csv(synthetic_dir / "wearables.csv")
    elif args.generate_data:
        logger.info("Generating synthetic data...")
        generator = SyntheticDataGenerator(random_seed=42)
        dataset = generator.generate_complete_dataset(n_participants=2000, days=180)
        generator.save_dataset(dataset, str(synthetic_dir))
        
        profiles = dataset['profiles']
        transactions = dataset['transactions']
        wearables = dataset['wearables']
    else:
        raise FileNotFoundError(
            f"Data not found at {synthetic_dir}. "
            "Run with --generate-data or run download_data.py first."
        )
    
    # Create modeling dataset
    logger.info("Creating modeling dataset...")
    X, y, feature_names, _ = create_modeling_dataset(
        profiles, transactions, wearables, target_col='cvd_outcome'
    )
    
    print(f"\nDataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Positive class: {y.sum()} ({y.mean():.2%})")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    
    print(f"Train: {len(y_train)}, Test: {len(y_test)}")
    
    # Train model
    print(f"\nTraining {args.model} model...")
    
    if args.model == 'xgboost':
        model = GradientBoostingModel(model_type='xgboost')
    elif args.model == 'lightgbm':
        model = GradientBoostingModel(model_type='lightgbm')
    elif args.model == 'ensemble':
        model = EnsembleModel(model_types=['xgboost'])
    elif args.model == 'dp':
        model = DPModel(config={'epsilon': args.epsilon, 'epochs': 30})
    elif args.model == 'dp_gb':
        model = DPGradientBoosting(epsilon=args.epsilon)
    else:
        raise ValueError(f"Unknown model type: {args.model}")
    
    # Fit model
    if hasattr(model, 'set_feature_names'):
        model.set_feature_names(feature_names)
    
    model.fit(X_train, y_train)
    
    # Evaluate
    metrics_calc = CVDMetrics()
    
    y_proba_train = model.predict_proba(X_train)[:, 1]
    y_proba_test = model.predict_proba(X_test)[:, 1]
    
    train_metrics = metrics_calc.calculate_all_metrics(y_train, y_proba_train)
    test_metrics = metrics_calc.calculate_all_metrics(y_test, y_proba_test)
    
    print("\n" + "=" * 40)
    print("Results")
    print("=" * 40)
    print(f"\nTraining Metrics:")
    print(f"  AUC-ROC: {train_metrics['auc_roc']:.4f}")
    print(f"  AUC-PR: {train_metrics['auc_pr']:.4f}")
    print(f"  Brier Score: {train_metrics['brier_score']:.4f}")
    
    print(f"\nTest Metrics:")
    print(f"  AUC-ROC: {test_metrics['auc_roc']:.4f}")
    print(f"  AUC-PR: {test_metrics['auc_pr']:.4f}")
    print(f"  Brier Score: {test_metrics['brier_score']:.4f}")
    print(f"  Sensitivity: {test_metrics['sensitivity']:.4f}")
    print(f"  Specificity: {test_metrics['specificity']:.4f}")
    
    # Save model
    model_path = output_dir / f"{args.model}_model.joblib"
    model.save(str(model_path))
    print(f"\nModel saved to: {model_path}")
    
    # Feature importance
    if hasattr(model, 'get_feature_importance'):
        importance = model.get_feature_importance()
        if importance is not None and len(importance) > 0:
            print("\nTop 10 Features:")
            for _, row in importance.head(10).iterrows():
                print(f"  {row['feature']}: {row['importance']:.4f}")
            
            importance.to_csv(output_dir / f"{args.model}_feature_importance.csv", index=False)
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
