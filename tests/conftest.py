"""
Pytest configuration and shared fixtures for CVD Risk Prediction tests.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import tempfile
import shutil

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ============================================================================
# Configuration
# ============================================================================

def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "gpu: marks tests that require GPU")
    config.addinivalue_line("markers", "requires_torch: marks tests that require PyTorch")


# ============================================================================
# Basic Data Fixtures
# ============================================================================

@pytest.fixture(scope="session")
def random_seed():
    """Fixed random seed for reproducibility."""
    return 42


@pytest.fixture(scope="function")
def set_random_seed(random_seed):
    """Set random seed before each test."""
    np.random.seed(random_seed)
    return random_seed


@pytest.fixture(scope="session")
def sample_size():
    """Default sample size for test data."""
    return 500


@pytest.fixture(scope="session")
def n_features():
    """Default number of features for test data."""
    return 20


@pytest.fixture(scope="function")
def binary_classification_data(sample_size, n_features, random_seed):
    """Generate binary classification data for testing."""
    np.random.seed(random_seed)
    
    X = np.random.randn(sample_size, n_features)
    # Create some signal
    true_coef = np.zeros(n_features)
    true_coef[:5] = np.array([0.5, -0.3, 0.4, -0.2, 0.3])
    
    logits = X @ true_coef + np.random.randn(sample_size) * 0.5
    probs = 1 / (1 + np.exp(-logits))
    y = (probs > 0.5).astype(int)
    
    # Ensure both classes are present
    if y.sum() == 0 or y.sum() == len(y):
        y[0] = 1
        y[1] = 0
    
    return X, y


@pytest.fixture(scope="function")
def binary_classification_data_split(binary_classification_data):
    """Split binary classification data into train/test."""
    from sklearn.model_selection import train_test_split
    
    X, y = binary_classification_data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


@pytest.fixture(scope="function")
def feature_names(n_features):
    """Generate feature names."""
    return [f"feature_{i}" for i in range(n_features)]


# ============================================================================
# CVD-Specific Data Fixtures
# ============================================================================

@pytest.fixture(scope="function")
def cvd_clinical_data(sample_size, random_seed):
    """Generate synthetic CVD clinical data."""
    np.random.seed(random_seed)
    
    data = pd.DataFrame({
        'age': np.random.randint(30, 80, sample_size),
        'sex': np.random.choice([0, 1], sample_size),
        'total_cholesterol': np.random.normal(200, 40, sample_size),
        'hdl_cholesterol': np.random.normal(50, 15, sample_size),
        'systolic_bp': np.random.normal(130, 20, sample_size),
        'diastolic_bp': np.random.normal(80, 12, sample_size),
        'smoker': np.random.choice([0, 1], sample_size, p=[0.7, 0.3]),
        'diabetes': np.random.choice([0, 1], sample_size, p=[0.85, 0.15]),
        'bp_treatment': np.random.choice([0, 1], sample_size, p=[0.8, 0.2]),
        'bmi': np.random.normal(27, 5, sample_size),
    })
    
    # Generate outcome correlated with risk factors
    risk_score = (
        0.05 * (data['age'] - 50) +
        0.3 * data['smoker'] +
        0.2 * data['diabetes'] +
        0.01 * (data['systolic_bp'] - 120) +
        0.005 * (data['total_cholesterol'] - 200) -
        0.01 * (data['hdl_cholesterol'] - 50)
    )
    prob = 1 / (1 + np.exp(-risk_score))
    data['cvd_outcome'] = (np.random.random(sample_size) < prob).astype(int)
    
    return data


@pytest.fixture(scope="function")
def transaction_data(sample_size, random_seed):
    """Generate synthetic transaction data."""
    np.random.seed(random_seed)
    
    n_transactions = sample_size * 50  # ~50 transactions per person
    
    data = pd.DataFrame({
        'user_id': np.random.randint(0, sample_size, n_transactions),
        'date': pd.date_range('2023-01-01', periods=n_transactions, freq='H'),
        'amount': np.abs(np.random.lognormal(3, 1, n_transactions)),
        'category': np.random.choice(
            ['grocery', 'restaurant', 'fast_food', 'alcohol', 'health', 'fitness'],
            n_transactions,
            p=[0.3, 0.2, 0.15, 0.1, 0.15, 0.1]
        ),
        'merchant': np.random.choice(
            ['Store_A', 'Store_B', 'Store_C', 'Store_D', 'Store_E'],
            n_transactions
        )
    })
    
    return data


@pytest.fixture(scope="function")
def wearable_data(sample_size, random_seed):
    """Generate synthetic wearable data."""
    np.random.seed(random_seed)
    
    n_days = 90
    n_records = sample_size * n_days
    
    data = pd.DataFrame({
        'user_id': np.repeat(np.arange(sample_size), n_days),
        'date': np.tile(pd.date_range('2023-01-01', periods=n_days), sample_size),
        'steps': np.maximum(0, np.random.normal(8000, 3000, n_records)).astype(int),
        'heart_rate_avg': np.random.normal(72, 10, n_records),
        'heart_rate_resting': np.random.normal(65, 8, n_records),
        'sleep_hours': np.clip(np.random.normal(7, 1.5, n_records), 3, 12),
        'active_minutes': np.maximum(0, np.random.normal(45, 30, n_records)).astype(int),
        'calories_burned': np.maximum(0, np.random.normal(2200, 400, n_records)).astype(int),
    })
    
    return data


@pytest.fixture(scope="function")
def survival_data(sample_size, random_seed):
    """Generate synthetic survival data."""
    np.random.seed(random_seed)
    
    # Generate covariates
    age = np.random.randint(40, 75, sample_size)
    smoker = np.random.choice([0, 1], sample_size, p=[0.7, 0.3])
    cholesterol = np.random.normal(200, 40, sample_size)
    
    # Generate survival times (Weibull distribution)
    baseline_hazard = 0.01
    hazard = baseline_hazard * np.exp(
        0.05 * (age - 50) + 0.5 * smoker + 0.005 * (cholesterol - 200)
    )
    
    # Generate event times
    event_time = np.random.exponential(1 / hazard)
    
    # Censoring
    censor_time = np.random.uniform(1, 15, sample_size)
    observed_time = np.minimum(event_time, censor_time)
    event_observed = (event_time <= censor_time).astype(int)
    
    data = pd.DataFrame({
        'time': observed_time,
        'event': event_observed,
        'age': age,
        'smoker': smoker,
        'cholesterol': cholesterol
    })
    
    return data


# ============================================================================
# Model Fixtures
# ============================================================================

@pytest.fixture(scope="function")
def trained_xgboost_model(binary_classification_data_split):
    """Create a trained XGBoost model."""
    from src.models.gradient_boosting import GradientBoostingModel
    
    X_train, X_test, y_train, y_test = binary_classification_data_split
    
    model = GradientBoostingModel(model_type='xgboost', config={
        'n_estimators': 50,
        'max_depth': 3,
        'learning_rate': 0.1
    })
    model.fit(X_train, y_train)
    
    return model, X_test, y_test


@pytest.fixture(scope="function")
def sklearn_classifier(binary_classification_data_split):
    """Create a simple sklearn classifier for testing."""
    from sklearn.ensemble import RandomForestClassifier
    
    X_train, X_test, y_train, y_test = binary_classification_data_split
    
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    
    return model, X_test, y_test


# ============================================================================
# Directory Fixtures
# ============================================================================

@pytest.fixture(scope="function")
def temp_dir():
    """Create a temporary directory for test outputs."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    # Cleanup
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture(scope="session")
def project_root_path():
    """Get project root path."""
    return project_root


@pytest.fixture(scope="session")
def data_dir(project_root_path):
    """Get data directory path."""
    return project_root_path / "data"


# ============================================================================
# Skip Conditions
# ============================================================================

@pytest.fixture(scope="session")
def torch_available():
    """Check if PyTorch is available."""
    try:
        import torch
        return True
    except ImportError:
        return False


@pytest.fixture(scope="session")
def gpu_available(torch_available):
    """Check if GPU is available."""
    if not torch_available:
        return False
    import torch
    return torch.cuda.is_available()


@pytest.fixture(scope="session")
def lifelines_available():
    """Check if lifelines is available."""
    try:
        import lifelines
        return True
    except ImportError:
        return False


@pytest.fixture(scope="session")
def shap_available():
    """Check if SHAP is available."""
    try:
        import shap
        return True
    except ImportError:
        return False


# ============================================================================
# Helper Functions
# ============================================================================

def assert_valid_probabilities(proba):
    """Assert that probabilities are valid (between 0 and 1)."""
    assert np.all(proba >= 0), "Probabilities must be >= 0"
    assert np.all(proba <= 1), "Probabilities must be <= 1"


def assert_valid_predictions(y_pred, n_samples):
    """Assert that predictions have correct shape and values."""
    assert len(y_pred) == n_samples, f"Expected {n_samples} predictions, got {len(y_pred)}"
    assert set(np.unique(y_pred)).issubset({0, 1}), "Predictions must be 0 or 1"


def assert_model_interface(model):
    """Assert that model has required interface methods."""
    assert hasattr(model, 'fit'), "Model must have fit method"
    assert hasattr(model, 'predict'), "Model must have predict method"
    assert hasattr(model, 'predict_proba'), "Model must have predict_proba method"
