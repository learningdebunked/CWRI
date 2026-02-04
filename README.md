# Cardiovascular Risk Prediction Using Retail Transaction Data and Wearable Metrics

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
├── config/
│   └── config.yaml
├── data/
│   ├── raw/                    # Raw downloaded datasets
│   ├── processed/              # Cleaned and processed data
│   └── synthetic/              # Generated synthetic data
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── data_loader.py      # Dataset loading utilities
│   │   ├── preprocessor.py     # Data preprocessing
│   │   └── synthetic_generator.py  # Synthetic data generation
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
│   │   └── uncertainty.py          # Bayesian, conformal prediction
│   ├── counterfactual/
│   │   ├── structural_causal_model.py  # Formal SCM with DAG
│   │   ├── causal_model.py         # ATE/CATE estimation
│   │   ├── interventions.py        # Behavioral interventions
│   │   └── simulator.py            # Counterfactual simulator
│   ├── evaluation/
│   │   ├── metrics.py              # Comprehensive CVD metrics
│   │   ├── validation.py           # Cross-validation, fairness
│   │   └── external_validation.py  # External cohort validation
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
├── results/                        # Analysis outputs
└── models/                         # Saved trained models
```

## Installation

```bash
pip install -r requirements.txt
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
