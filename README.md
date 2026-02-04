# Cardiovascular Risk Prediction Using Retail Transaction Data and Wearable Metrics

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A privacy-preserving machine learning approach with counterfactual behavior simulation for cardiovascular disease (CVD) risk prediction.

## Project Overview

This project implements a comprehensive framework for cardiovascular risk assessment by integrating:
- **Retail transaction patterns** (food purchase behavior as proxy for diet quality)
- **Wearable health metrics** (physical activity, sleep, heart rate variability)
- **Privacy-preserving ML** (federated learning with secure aggregation, differential privacy)
- **Structural causal models** (formal DAG-based causal inference)
- **Counterfactual simulation** (interventional analysis for behavioral modifications)
- **Survival analysis** (Cox proportional hazards for time-to-event modeling)
- **Clinical risk score comparison** (Framingham, ASCVD Pooled Cohort Equations)
- **Uncertainty quantification** (Bayesian ensembles, conformal prediction)
- **Model interpretability** (SHAP integration, attention-based explanations)
- **Comprehensive evaluation** (calibration, decision curves, temporal validation)

## Key Features

### Deep Learning Models
- **MLP with Attention**: Multi-layer perceptron with attention mechanism for feature importance
- **TabNet**: Attentive interpretable tabular learning with sequential attention
- **Tabular Transformer**: FT-Transformer style architecture treating features as tokens
- Ensemble methods combining traditional ML and deep learning
- Attention-based feature importance for interpretability

### Causal Inference Framework
- Formal structural causal model (SCM) with CVD-specific DAG
- Do-calculus for interventional queries
- Backdoor and frontdoor adjustment identification
- Average Treatment Effect (ATE) estimation with confidence intervals

### Privacy-Preserving Methods
- Differential privacy with formal ε-δ guarantees via moments accountant
- Secure federated learning with Shamir's secret sharing
- Secure aggregation protocols ensuring server learns only aggregates

### Clinical Validation
- Comparison with Framingham Risk Score and ASCVD PCE
- Net Reclassification Improvement (NRI) and Integrated Discrimination Improvement (IDI)
- External validation framework following TRIPOD guidelines
- Transportability analysis across populations

### Uncertainty Quantification
- Bayesian ensemble with epistemic/aleatoric uncertainty decomposition
- Conformal prediction with coverage guarantees
- Bootstrap confidence intervals for all metrics

### Model Calibration & Decision Analysis
- **Calibration Assessment**: Hosmer-Lemeshow test, Expected Calibration Error (ECE), Spiegelhalter's z-test
- **Recalibration Methods**: Platt scaling, isotonic regression, beta calibration
- **Decision Curve Analysis**: Net benefit curves, treat-all/treat-none comparison
- **Clinical Utility Metrics**: Number Needed to Treat (NNT), intervention thresholds

### SHAP-Based Interpretability
- TreeExplainer for gradient boosting models (XGBoost, LightGBM)
- KernelExplainer for any black-box model
- Summary plots, dependence plots, waterfall plots
- Local and global feature importance with interaction effects

### Temporal Validation Framework
- **Temporal Cross-Validation**: Time-respecting train/test splits
- **Rolling Window Validation**: Simulates prospective deployment
- **Temporal Stability Analysis**: Performance drift detection across time periods
- **Prospective Validation Simulation**: Model update strategies

### Ablation Study Framework
- **Feature Group Ablation**: Systematic evaluation of feature group contributions
- **Behavioral vs Traditional**: Quantify improvement from transaction/wearable data
- **Incremental Addition**: Step-wise feature group addition analysis
- **Leave-One-Out**: Individual feature group importance

### Sensitivity Analysis
- **Missing Data Robustness**: MCAR, MAR, MNAR pattern analysis
- **Outlier Sensitivity**: Injection and removal impact assessment
- **Feature Perturbation**: Gaussian noise sensitivity
- **Label Noise Tolerance**: Robustness to annotation errors
- **Learning Curves**: Sample size requirements

### Hyperparameter Optimization
- **Optuna Integration**: Bayesian optimization with TPE sampler
- **Predefined Search Spaces**: XGBoost, LightGBM, Random Forest, MLP
- **Early Stopping & Pruning**: Efficient trial management
- **Parameter Importance**: Hyperparameter sensitivity analysis

### Model Persistence & Registry
- **Unified Save/Load**: Support for sklearn, XGBoost, LightGBM, PyTorch
- **Metadata Tracking**: Training info, performance metrics, data hashes
- **Model Versioning**: Registry with production promotion
- **Reproducibility**: Complete experiment tracking

## Datasets Used

Since UK Biobank requires special access, we use publicly available datasets and synthetic data:

1. **UCI Heart Disease Dataset** - Classic CVD prediction dataset
2. **Framingham Heart Study** - CVD risk factors and outcomes (synthetic proxy)
3. **NHANES-like synthetic data** - National Health and Nutrition patterns
4. **Synthetic behavioral data** - Transaction and wearable patterns correlated with CVD risk

## Project Structure

```
CWRI/
├── README.md
├── requirements.txt
├── pyproject.toml
├── Makefile
├── config/
│   └── config.yaml
├── data/
│   ├── raw/                    # Raw downloaded datasets
│   ├── processed/              # Cleaned and processed data
│   └── synthetic/              # Generated synthetic data
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── data_loader.py          # Dataset loading utilities
│   │   ├── preprocessor.py         # Data preprocessing
│   │   ├── synthetic_generator.py  # Synthetic data generation
│   │   └── ukbiobank_loader.py     # UK Biobank-style data loader
│   ├── features/
│   │   ├── transaction_features.py  # Retail transaction features
│   │   ├── wearable_features.py     # Wearable device features
│   │   ├── feature_engineering.py   # Combined feature pipeline
│   │   └── longitudinal_features.py # Temporal pattern extraction
│   ├── models/
│   │   ├── base_model.py           # Base model class
│   │   ├── gradient_boosting.py    # XGBoost/LightGBM models
│   │   ├── deep_learning.py        # MLP, TabNet, Transformer
│   │   ├── differential_privacy.py # DP-SGD implementation
│   │   ├── federated_learning.py   # Basic federated learning
│   │   ├── secure_federated.py     # Secure FL with privacy guarantees
│   │   ├── survival_analysis.py    # Cox PH, Kaplan-Meier
│   │   ├── clinical_risk_scores.py # Framingham, ASCVD calculators
│   │   ├── interpretability.py     # SHAP, causal attribution
│   │   ├── uncertainty.py          # Bayesian, conformal prediction
│   │   ├── shap_explainer.py       # SHAP integration module
│   │   ├── model_persistence.py    # Save/load with versioning
│   │   ├── hyperparameter_tuning.py # Optuna optimization
│   │   └── model_correctness.py    # Reference implementation verification
│   ├── counterfactual/
│   │   ├── structural_causal_model.py  # Formal SCM with DAG
│   │   ├── causal_model.py         # ATE/CATE estimation
│   │   ├── interventions.py        # Behavioral interventions
│   │   └── simulator.py            # Counterfactual simulator
│   ├── evaluation/
│   │   ├── metrics.py              # Comprehensive CVD metrics
│   │   ├── validation.py           # Cross-validation, fairness
│   │   ├── external_validation.py  # External cohort validation
│   │   ├── calibration.py          # Calibration assessment & recalibration
│   │   ├── decision_curve.py       # Decision curve analysis, NRI, IDI
│   │   ├── subgroup_analysis.py    # Demographic subgroup evaluation
│   │   ├── temporal_validation.py  # Time-based validation
│   │   ├── ablation_study.py       # Feature group ablation
│   │   └── sensitivity_analysis.py # Robustness analysis
│   └── visualization/
│       └── plots.py                # Publication-quality figures
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_counterfactual_analysis.ipynb
│   └── 05_results_visualization.ipynb
├── scripts/
│   ├── download_data.py            # Download public datasets
│   ├── train_model.py              # Training script
│   ├── run_analysis.py             # Basic analysis pipeline
│   └── run_complete_analysis.py    # Full analysis with all components
├── tests/
│   ├── conftest.py                 # Pytest fixtures
│   ├── test_models.py              # Model unit tests
│   ├── test_evaluation.py          # Evaluation tests
│   ├── test_calibration.py         # Calibration tests
│   ├── test_decision_curve.py      # DCA tests
│   └── ...                         # Additional test modules
├── results/                        # Analysis outputs
└── models/                         # Saved trained models
```

## Installation

### Basic Installation
```bash
pip install -r requirements.txt
```

### Optional Dependencies
```bash
# For SHAP explanations
pip install shap

# For hyperparameter optimization
pip install optuna

# For deep learning models
pip install torch

# For differential privacy
pip install opacus

# Install all optional dependencies
pip install shap optuna torch opacus
```

## Quick Start

```bash
# 1. Download datasets and generate synthetic data
python scripts/download_data.py

# 2. Run complete analysis pipeline (recommended)
python scripts/run_complete_analysis.py

# 3. Or run basic analysis
python scripts/run_analysis.py

# 4. Explore via notebooks
jupyter notebook notebooks/

# 5. Run tests
pytest tests/ -v
```

## Usage Examples

### Model Training with Hyperparameter Tuning
```python
from src.models import HyperparameterTuner, save_model

# Tune XGBoost model
tuner = HyperparameterTuner(model_type='xgboost', n_trials=100)
results = tuner.tune(X_train, y_train)
best_model = tuner.get_best_model()

# Train and save
best_model.fit(X_train, y_train)
save_model(best_model, 'models/xgb_tuned', metadata={'metrics': {'auc': 0.85}})
```

### SHAP Explanations
```python
from src.models import SHAPExplainer

explainer = SHAPExplainer(model, model_type='tree', feature_names=feature_names)
explainer.fit(X_train[:100], X_test)

# Get feature importance
importance_df = explainer.get_feature_importance()

# Generate plots
explainer.plot_summary(save_path='results/shap_summary.png')
explainer.plot_waterfall(idx=0, save_path='results/shap_waterfall.png')
```

### Calibration Assessment
```python
from src.evaluation import CalibrationMetrics, CalibrationRecalibrator

# Assess calibration
metrics = CalibrationMetrics(n_bins=10)
report = metrics.comprehensive_calibration_report(y_test, y_prob, model_name='XGBoost')
print(f"ECE: {report['summary']['ece']:.4f}")
print(f"Hosmer-Lemeshow p-value: {report['summary']['hl_p_value']:.4f}")

# Recalibrate if needed
recalibrator = CalibrationRecalibrator()
recalibrator.fit_platt(y_val, model.predict_proba(X_val)[:, 1])
y_prob_calibrated = recalibrator.transform(y_prob)
```

### Decision Curve Analysis
```python
from src.evaluation import DecisionCurveAnalysis, NetReclassificationIndex

# Decision curve analysis
dca = DecisionCurveAnalysis()
results = dca.analyze(y_test, {'ML Model': y_prob_ml, 'Framingham': y_prob_fram})
dca.plot(results, save_path='results/decision_curve.png')

# NRI/IDI comparison
nri_calc = NetReclassificationIndex(risk_categories=[0.05, 0.10, 0.20])
comparison = nri_calc.compare_models(y_test, y_prob_old, y_prob_new)
print(f"NRI: {comparison['nri']:.4f}, IDI: {comparison['idi']:.4f}")
```

### Temporal Validation
```python
from src.evaluation import TemporalValidator, temporal_train_test_split

# Temporal train/test split
X_train, X_test, y_train, y_test = temporal_train_test_split(
    X, y, time_index, test_size=0.2
)

# Temporal cross-validation
validator = TemporalValidator(model)
results = validator.temporal_cross_validate(X, y, time_index, n_splits=5)
print(f"Mean AUC: {results['auc_roc'].mean():.4f} ± {results['auc_roc'].std():.4f}")
```

### Ablation Study
```python
from src.evaluation import AblationStudy, run_ablation_study

study = AblationStudy(model, feature_names)

# Full ablation
results = study.run_full_ablation(X, y)

# Behavioral vs traditional comparison
comparison = study.run_behavioral_vs_traditional(X, y)
print(f"AUC gain from behavioral data: {comparison['behavioral_improvement']['auc_gain']:.4f}")
```

### Sensitivity Analysis
```python
from src.evaluation import SensitivityAnalyzer

analyzer = SensitivityAnalyzer(model, feature_names)
results = analyzer.run_full_analysis(X, y)
summary = analyzer.get_robustness_summary(results)
print(f"Overall robustness score: {summary['overall_robustness']:.4f}")
```

### Counterfactual Simulation
```python
from src.counterfactual import CounterfactualSimulator, InterventionLibrary

simulator = CounterfactualSimulator(prediction_model, causal_model)

# Simulate diet improvement intervention
result = simulator.simulate_intervention(
    X_patient, 
    InterventionLibrary.DIET_IMPROVEMENT
)
print(f"Risk reduction: {result['mean_risk_reduction']:.2%}")
print(f"NNT: {result['nnt']:.1f}")
```

## Hypotheses Validated

The project validates the following hypotheses:

| Hypothesis | Description | Validation Method |
|------------|-------------|-------------------|
| **H1** | Behavioral data (transactions, wearables) improves CVD prediction | SHAP feature importance, ablation study |
| **H2** | Privacy-preserving methods maintain prediction performance | AUC comparison (standard vs DP vs FL) |
| **H3** | ML model outperforms clinical risk scores | NRI, IDI vs Framingham/ASCVD |
| **H4** | Counterfactual analysis identifies effective interventions | ARR, RRR, NNT for interventions |
| **H5** | Model generalizes to external populations | Transportability index, external AUC |

## Methodology Alignment with Paper

This codebase implements the methodology described in the paper:

1. **Data Integration**: Combines clinical, transaction, and wearable data streams
2. **Causal Framework**: Uses structural causal models for valid intervention analysis
3. **Privacy Preservation**: Formal DP guarantees (ε, δ) and secure aggregation
4. **Time-to-Event Modeling**: Cox PH for longitudinal CVD risk
5. **External Validation**: TRIPOD-compliant validation protocol
6. **Uncertainty Quantification**: Calibrated predictions with confidence intervals

## Technical Details

### Calibration Metrics

| Metric | Description | Interpretation |
|--------|-------------|----------------|
| **Hosmer-Lemeshow** | χ² test comparing observed vs expected events | p > 0.05 indicates good calibration |
| **ECE** | Expected Calibration Error (mean bin deviation) | Lower is better, < 0.05 is good |
| **Calibration Slope** | Logistic regression slope of predictions | Ideal = 1.0 |
| **Spiegelhalter's z** | Tests if Brier score equals expected | p > 0.05 indicates calibration |

### Decision Curve Analysis Metrics

| Metric | Formula | Use Case |
|--------|---------|----------|
| **Net Benefit** | TP/n - FP/n × (pt/(1-pt)) | Clinical utility at threshold pt |
| **NRI** | P(up\|event) - P(down\|event) + P(down\|non-event) - P(up\|non-event) | Reclassification improvement |
| **IDI** | (IS_new - IS_old) - (IP_new - IP_old) | Discrimination improvement |
| **NNT** | 1 / (Prevalence × Sensitivity × RRR) | Patients to treat per event prevented |

### Privacy Guarantees

| Method | Privacy Parameter | Guarantee |
|--------|-------------------|-----------|
| **DP-SGD** | (ε, δ) | Differential privacy via gradient clipping + noise |
| **Moments Accountant** | Composition | Tight privacy budget tracking |
| **Secure Aggregation** | Shamir's (t, n) | Server learns only aggregate updates |

### Feature Groups for Ablation

| Group | Features | Data Source |
|-------|----------|-------------|
| **Demographic** | age, sex, ethnicity, SES | Baseline survey |
| **Clinical** | BMI, BP, waist circumference | Physical exam |
| **Biomarkers** | cholesterol, glucose, HbA1c, CRP | Blood tests |
| **Lifestyle** | smoking, alcohol, activity (self-report) | Questionnaire |
| **Transaction** | healthy food ratio, diet diversity, spending | Retail data |
| **Wearable** | steps, MVPA, sleep, sedentary time | Accelerometer |

### Sensitivity Analysis Types

| Analysis | Description | Robustness Indicator |
|----------|-------------|---------------------|
| **MCAR** | Missing Completely At Random | AUC at 20% missing / baseline |
| **MAR** | Missing At Random (conditional) | Pattern-dependent performance |
| **MNAR** | Missing Not At Random | Worst-case scenario |
| **Outlier Injection** | Add extreme values | AUC at 5% outliers / baseline |
| **Label Noise** | Flip random labels | AUC at 5% noise / baseline |
| **Learning Curve** | Vary sample size | Minimum viable sample size |

## API Reference

### Models Module
```python
from src.models import (
    GradientBoostingModel,      # XGBoost/LightGBM wrapper
    DeepLearningClassifier,     # MLP, TabNet, Transformer
    DPModel,                    # Differential privacy model
    FederatedLearning,          # Basic federated learning
    SecureFederatedLearning,    # Secure aggregation + DP
    SHAPExplainer,              # SHAP integration
    HyperparameterTuner,        # Optuna optimization
    ModelPersistence,           # Save/load utilities
    BayesianRiskPredictor,      # Uncertainty quantification
    ConformalPredictor,         # Coverage guarantees
)
```

### Evaluation Module
```python
from src.evaluation import (
    CVDMetrics,                 # AUC, Brier, C-index
    CalibrationMetrics,         # H-L, ECE, calibration slope
    CalibrationRecalibrator,    # Platt, isotonic, beta
    DecisionCurveAnalysis,      # Net benefit curves
    NetReclassificationIndex,   # NRI, IDI
    SubgroupAnalyzer,           # Fairness metrics
    TemporalValidator,          # Time-based CV
    AblationStudy,              # Feature group analysis
    SensitivityAnalyzer,        # Robustness testing
)
```

### Counterfactual Module
```python
from src.counterfactual import (
    StructuralCausalModel,      # DAG-based SCM
    CausalModel,                # ATE/CATE estimation
    CounterfactualSimulator,    # Intervention simulation
    InterventionLibrary,        # Predefined interventions
)
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test module
pytest tests/test_calibration.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run fast tests only (skip slow integration tests)
pytest tests/ -v -m "not slow"
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Make changes and add tests
4. Run tests (`pytest tests/ -v`)
5. Commit changes (`git commit -am 'Add new feature'`)
6. Push to branch (`git push origin feature/new-feature`)
7. Create Pull Request

## License

MIT License

## Citation

If you use this code, please cite:
```bibtex
@article{cvd_retail_wearable_2024,
  title={Predicting Cardiovascular Risk Using Retail Transaction Data and Consumer Wearable Metrics: A Privacy-Preserving Approach with Causal Behavioral Interventions},
  author={[Author Names]},
  journal={[Journal]},
  year={2024}
}
```

## Acknowledgments

- UK Biobank for inspiring the data structure
- SHAP library for model interpretability
- Optuna for hyperparameter optimization
- Opacus for differential privacy implementation
