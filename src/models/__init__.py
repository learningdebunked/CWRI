"""Machine learning models for CVD risk prediction."""

import logging

logger = logging.getLogger(__name__)

from .base_model import BaseModel
from .gradient_boosting import GradientBoostingModel
from .differential_privacy import DPModel, DPGradientBoosting
from .federated_learning import FederatedLearning
from .survival_analysis import CoxProportionalHazards, SurvivalDataGenerator
from .clinical_risk_scores import FraminghamRiskScore, ASCVDPooledCohort, RiskScoreComparison
try:
    from .interpretability import ModelInterpreter, CausalFeatureAttribution
except Exception as e:
    ModelInterpreter = None
    CausalFeatureAttribution = None
    logger.warning("Interpretability modules unavailable (%s).", e)
from .uncertainty import BayesianRiskPredictor, ConformalPredictor, EnsembleUncertainty
from .secure_federated import SecureFederatedLearning, SecureAggregator, PrivacyAccountant
from .deep_learning import DeepLearningClassifier, EnsembleDeepLearning
try:
    from .shap_explainer import SHAPExplainer, explain_model
except Exception as e:
    SHAPExplainer = None
    explain_model = None
    logger.warning("SHAP explainer unavailable (%s).", e)
from .model_persistence import ModelPersistence, ModelMetadata, ModelRegistry, save_model, load_model
from .hyperparameter_tuning import HyperparameterTuner, OptunaOptimizer, HyperparameterSpace, tune_model
from .train_with_integrated_data import IntegratedModelTrainer, train_cvd_models_with_integrated_data

__all__ = [
    "BaseModel", 
    "GradientBoostingModel", 
    "DPModel",
    "DPGradientBoosting",
    "FederatedLearning",
    "CoxProportionalHazards",
    "SurvivalDataGenerator",
    "FraminghamRiskScore",
    "ASCVDPooledCohort",
    "RiskScoreComparison",
    "ModelInterpreter",
    "CausalFeatureAttribution",
    "BayesianRiskPredictor",
    "ConformalPredictor",
    "EnsembleUncertainty",
    "SecureFederatedLearning",
    "SecureAggregator",
    "PrivacyAccountant",
    "DeepLearningClassifier",
    "EnsembleDeepLearning",
    "SHAPExplainer",
    "explain_model",
    "ModelPersistence",
    "ModelMetadata",
    "ModelRegistry",
    "save_model",
    "load_model",
    "HyperparameterTuner",
    "OptunaOptimizer",
    "HyperparameterSpace",
    "tune_model",
    "IntegratedModelTrainer",
    "train_cvd_models_with_integrated_data"
]
