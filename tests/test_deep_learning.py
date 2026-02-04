"""
Tests for deep learning models.
"""

import pytest
import numpy as np
from sklearn.metrics import roc_auc_score


# Check if PyTorch is available
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@pytest.mark.requires_torch
@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
class TestDeepLearningClassifier:
    """Tests for DeepLearningClassifier."""
    
    def test_import(self):
        """Test that DeepLearningClassifier can be imported."""
        from src.models.deep_learning import DeepLearningClassifier
        assert DeepLearningClassifier is not None
    
    def test_mlp_initialization(self):
        """Test MLP initialization."""
        from src.models.deep_learning import DeepLearningClassifier
        
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[64, 32],
            n_epochs=10
        )
        assert model.architecture == 'mlp'
    
    def test_tabnet_initialization(self):
        """Test TabNet initialization."""
        from src.models.deep_learning import DeepLearningClassifier
        
        model = DeepLearningClassifier(
            architecture='tabnet',
            n_epochs=10
        )
        assert model.architecture == 'tabnet'
    
    def test_transformer_initialization(self):
        """Test Transformer initialization."""
        from src.models.deep_learning import DeepLearningClassifier
        
        model = DeepLearningClassifier(
            architecture='transformer',
            n_epochs=10
        )
        assert model.architecture == 'transformer'
    
    def test_invalid_architecture(self):
        """Test that invalid architecture raises error."""
        from src.models.deep_learning import DeepLearningClassifier
        
        with pytest.raises(ValueError):
            model = DeepLearningClassifier(architecture='invalid')
            model.fit(np.random.randn(100, 10), np.random.randint(0, 2, 100))
    
    def test_mlp_fit(self, binary_classification_data):
        """Test MLP fitting."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X, y = binary_classification_data
        
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32, 16],
            n_epochs=5,
            verbose=False
        )
        model.fit(X, y)
        
        assert model.model is not None
    
    def test_mlp_predict(self, binary_classification_data_split):
        """Test MLP prediction."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32, 16],
            n_epochs=5,
            verbose=False
        )
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        
        assert len(predictions) == len(y_test)
        assert set(np.unique(predictions)).issubset({0, 1})
    
    def test_mlp_predict_proba(self, binary_classification_data_split):
        """Test MLP probability prediction."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32, 16],
            n_epochs=5,
            verbose=False
        )
        model.fit(X_train, y_train)
        
        proba = model.predict_proba(X_test)
        
        assert proba.shape == (len(y_test), 2)
        assert np.all(proba >= 0) and np.all(proba <= 1)
        assert np.allclose(proba.sum(axis=1), 1)
    
    def test_tabnet_fit_predict(self, binary_classification_data_split):
        """Test TabNet fit and predict."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = DeepLearningClassifier(
            architecture='tabnet',
            n_epochs=5,
            verbose=False
        )
        model.fit(X_train, y_train)
        
        proba = model.predict_proba(X_test)
        
        assert len(proba) == len(y_test)
    
    def test_transformer_fit_predict(self, binary_classification_data_split):
        """Test Transformer fit and predict."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = DeepLearningClassifier(
            architecture='transformer',
            n_epochs=5,
            verbose=False
        )
        model.fit(X_train, y_train)
        
        proba = model.predict_proba(X_test)
        
        assert len(proba) == len(y_test)
    
    def test_attention_weights(self, binary_classification_data_split):
        """Test attention weight extraction."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32, 16],
            n_epochs=5,
            use_attention=True,
            verbose=False
        )
        model.fit(X_train, y_train)
        
        # Get feature importance from attention
        importance = model.get_feature_importance()
        
        assert importance is not None or model.feature_importances_ is not None
    
    def test_early_stopping(self, binary_classification_data_split):
        """Test early stopping functionality."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32, 16],
            n_epochs=100,  # High epochs
            early_stopping_patience=3,  # Low patience
            verbose=False
        )
        model.fit(X_train, y_train)
        
        # Should stop before 100 epochs
        assert len(model.training_history) < 100
    
    def test_evaluate(self, binary_classification_data_split):
        """Test model evaluation."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[64, 32],
            n_epochs=20,
            verbose=False
        )
        model.fit(X_train, y_train)
        
        metrics = model.evaluate(X_test, y_test)
        
        assert 'auc_roc' in metrics
        assert 'accuracy' in metrics
        assert 0 <= metrics['auc_roc'] <= 1
    
    def test_reproducibility(self, binary_classification_data_split):
        """Test that same seed produces same results."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model1 = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32],
            n_epochs=5,
            random_state=42,
            verbose=False
        )
        model1.fit(X_train, y_train)
        proba1 = model1.predict_proba(X_test)
        
        model2 = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32],
            n_epochs=5,
            random_state=42,
            verbose=False
        )
        model2.fit(X_train, y_train)
        proba2 = model2.predict_proba(X_test)
        
        # Should be very close (may not be exact due to GPU non-determinism)
        np.testing.assert_array_almost_equal(proba1, proba2, decimal=1)


@pytest.mark.requires_torch
@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
class TestEnsembleDeepLearning:
    """Tests for EnsembleDeepLearning."""
    
    def test_import(self):
        """Test that EnsembleDeepLearning can be imported."""
        from src.models.deep_learning import EnsembleDeepLearning
        assert EnsembleDeepLearning is not None
    
    def test_initialization(self):
        """Test ensemble initialization."""
        from src.models.deep_learning import EnsembleDeepLearning
        
        ensemble = EnsembleDeepLearning(
            architectures=['mlp', 'tabnet'],
            n_epochs=5
        )
        assert len(ensemble.architectures) == 2
    
    def test_fit(self, binary_classification_data_split):
        """Test ensemble fitting."""
        from src.models.deep_learning import EnsembleDeepLearning
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        ensemble = EnsembleDeepLearning(
            architectures=['mlp'],  # Just one for speed
            n_epochs=5
        )
        ensemble.fit(X_train, y_train)
        
        assert len(ensemble.models) == 1
    
    def test_predict_proba(self, binary_classification_data_split):
        """Test ensemble probability prediction."""
        from src.models.deep_learning import EnsembleDeepLearning
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        ensemble = EnsembleDeepLearning(
            architectures=['mlp'],
            n_epochs=5
        )
        ensemble.fit(X_train, y_train)
        
        proba = ensemble.predict_proba(X_test)
        
        assert proba.shape == (len(y_test), 2)
        assert np.all(proba >= 0) and np.all(proba <= 1)
    
    def test_weighted_ensemble(self, binary_classification_data_split):
        """Test weighted ensemble."""
        from src.models.deep_learning import EnsembleDeepLearning
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        ensemble = EnsembleDeepLearning(
            architectures=['mlp'],
            n_epochs=5,
            ensemble_method='weighted'
        )
        ensemble.fit(X_train, y_train)
        
        # Weights should sum to 1
        assert abs(sum(ensemble.weights.values()) - 1.0) < 0.01
    
    def test_evaluate(self, binary_classification_data_split):
        """Test ensemble evaluation."""
        from src.models.deep_learning import EnsembleDeepLearning
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        ensemble = EnsembleDeepLearning(
            architectures=['mlp'],
            n_epochs=5
        )
        ensemble.fit(X_train, y_train)
        
        results = ensemble.evaluate(X_test, y_test)
        
        assert 'ensemble' in results
        assert 'auc_roc' in results['ensemble']


@pytest.mark.requires_torch
@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
class TestNeuralNetworkComponents:
    """Tests for neural network components."""
    
    def test_attention_layer(self):
        """Test AttentionLayer."""
        from src.models.deep_learning import AttentionLayer
        
        layer = AttentionLayer(input_dim=20, attention_dim=32)
        
        x = torch.randn(16, 20)  # batch_size=16, features=20
        weighted, weights = layer(x)
        
        assert weighted.shape == x.shape
        assert weights.shape == x.shape
        assert torch.allclose(weights.sum(dim=-1), torch.ones(16), atol=1e-5)
    
    def test_mlp_model(self):
        """Test CVDMLPModel."""
        from src.models.deep_learning import CVDMLPModel
        
        model = CVDMLPModel(
            input_dim=20,
            hidden_dims=[64, 32],
            use_attention=True
        )
        
        x = torch.randn(16, 20)
        output = model(x)
        
        assert output.shape == (16, 1)
        assert torch.all(output >= 0) and torch.all(output <= 1)
    
    def test_tabnet_model(self):
        """Test TabNetModel."""
        from src.models.deep_learning import TabNetModel
        
        model = TabNetModel(
            input_dim=20,
            n_d=32,
            n_a=32,
            n_steps=3
        )
        
        x = torch.randn(16, 20)
        output = model(x)
        
        assert output.shape == (16, 1)
        assert torch.all(output >= 0) and torch.all(output <= 1)
    
    def test_transformer_model(self):
        """Test TabularTransformer."""
        from src.models.deep_learning import TabularTransformer
        
        model = TabularTransformer(
            input_dim=20,
            d_model=32,
            n_heads=4,
            n_layers=2
        )
        
        x = torch.randn(16, 20)
        output = model(x)
        
        assert output.shape == (16, 1)
        assert torch.all(output >= 0) and torch.all(output <= 1)


@pytest.mark.requires_torch
@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
class TestDeepLearningPerformance:
    """Performance tests for deep learning models."""
    
    @pytest.mark.slow
    def test_mlp_achieves_reasonable_auc(self, binary_classification_data_split):
        """Test that MLP achieves reasonable AUC."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[128, 64, 32],
            n_epochs=50,
            verbose=False
        )
        model.fit(X_train, y_train)
        
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        
        # Should achieve better than random
        assert auc > 0.55
    
    @pytest.mark.slow
    def test_tabnet_achieves_reasonable_auc(self, binary_classification_data_split):
        """Test that TabNet achieves reasonable AUC."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = DeepLearningClassifier(
            architecture='tabnet',
            n_epochs=50,
            verbose=False
        )
        model.fit(X_train, y_train)
        
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        
        # Should achieve better than random
        assert auc > 0.55


class TestDeepLearningWithoutTorch:
    """Tests for deep learning module when PyTorch is not available."""
    
    def test_import_without_torch(self):
        """Test that module can be imported even without PyTorch."""
        # This should not raise an error
        from src.models.deep_learning import DeepLearningClassifier
        assert DeepLearningClassifier is not None
    
    @pytest.mark.skipif(TORCH_AVAILABLE, reason="Test only when PyTorch not installed")
    def test_fit_raises_without_torch(self, binary_classification_data):
        """Test that fit raises ImportError without PyTorch."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X, y = binary_classification_data
        model = DeepLearningClassifier()
        
        with pytest.raises(ImportError):
            model.fit(X, y)


@pytest.mark.requires_torch
@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
class TestNumericalStability:
    """Tests for numerical stability features."""
    
    def test_safe_math_functions(self):
        """Test safe mathematical functions."""
        from src.models.deep_learning import (
            safe_exp, safe_log, safe_divide, clip_probabilities,
            EPS, MAX_EXP, MIN_PROB, MAX_PROB
        )
        
        # Test safe_exp prevents overflow
        large_values = np.array([100, 200, 500])
        result = safe_exp(large_values)
        assert np.all(np.isfinite(result))
        assert np.all(result <= np.exp(MAX_EXP))
        
        # Test safe_log prevents log(0)
        small_values = np.array([0, 1e-10, 0.5])
        result = safe_log(small_values)
        assert np.all(np.isfinite(result))
        
        # Test safe_divide prevents division by zero
        numerator = np.array([1.0, 2.0, 3.0])
        denominator = np.array([0.0, 0.0, 1.0])
        result = safe_divide(numerator, denominator)
        assert np.all(np.isfinite(result))
        
        # Test clip_probabilities
        proba = np.array([-0.1, 0.0, 0.5, 1.0, 1.1])
        clipped = clip_probabilities(proba)
        assert np.all(clipped >= MIN_PROB)
        assert np.all(clipped <= MAX_PROB)
    
    def test_torch_safe_functions(self):
        """Test PyTorch safe functions."""
        from src.models.deep_learning import (
            safe_exp_torch, safe_log_torch, check_tensor_health
        )
        
        # Test safe_exp_torch
        large_tensor = torch.tensor([100.0, 200.0, 500.0])
        result = safe_exp_torch(large_tensor)
        assert torch.all(torch.isfinite(result))
        
        # Test safe_log_torch
        small_tensor = torch.tensor([0.0, 1e-10, 0.5])
        result = safe_log_torch(small_tensor)
        assert torch.all(torch.isfinite(result))
        
        # Test check_tensor_health
        healthy_tensor = torch.tensor([1.0, 2.0, 3.0])
        assert check_tensor_health(healthy_tensor, "test") == True
        
        nan_tensor = torch.tensor([1.0, float('nan'), 3.0])
        assert check_tensor_health(nan_tensor, "test") == False
        
        inf_tensor = torch.tensor([1.0, float('inf'), 3.0])
        assert check_tensor_health(inf_tensor, "test") == False
    
    def test_numerically_stable_bce_loss(self):
        """Test NumericallyStableBCELoss."""
        from src.models.deep_learning import NumericallyStableBCELoss
        
        criterion = NumericallyStableBCELoss()
        
        # Normal case
        pred = torch.tensor([[0.7], [0.3], [0.5]])
        target = torch.tensor([[1.0], [0.0], [1.0]])
        loss = criterion(pred, target)
        assert torch.isfinite(loss)
        
        # Edge case: predictions at boundaries
        pred_extreme = torch.tensor([[0.0], [1.0], [0.5]])
        target = torch.tensor([[0.0], [1.0], [0.5]])
        loss = criterion(pred_extreme, target)
        assert torch.isfinite(loss)
    
    def test_gradient_monitor(self):
        """Test GradientMonitor."""
        from src.models.deep_learning import GradientMonitor
        
        # Create simple model
        model = torch.nn.Linear(10, 1)
        monitor = GradientMonitor(model)
        
        # Forward and backward pass
        x = torch.randn(5, 10)
        y = torch.randn(5, 1)
        output = model(x)
        loss = torch.nn.functional.mse_loss(output, y)
        loss.backward()
        
        # Check gradients
        stats = monitor.check_gradients()
        
        assert 'total_norm' in stats
        assert 'max_grad' in stats
        assert 'nan_count' in stats
        assert 'inf_count' in stats
        assert stats['nan_count'] == 0
        assert stats['inf_count'] == 0
        assert not monitor.has_anomaly()
    
    def test_gradient_clipping_config(self, binary_classification_data):
        """Test configurable gradient clipping."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X, y = binary_classification_data
        
        # Test with different max_grad_norm values
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32, 16],
            n_epochs=3,
            max_grad_norm=0.5,  # Aggressive clipping
            verbose=False
        )
        model.fit(X, y)
        assert model.model is not None
    
    def test_stable_loss_config(self, binary_classification_data):
        """Test stable loss configuration."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X, y = binary_classification_data
        
        # Test with stable loss enabled
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32, 16],
            n_epochs=3,
            use_stable_loss=True,
            verbose=False
        )
        model.fit(X, y)
        
        # Test with stable loss disabled
        model2 = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32, 16],
            n_epochs=3,
            use_stable_loss=False,
            verbose=False
        )
        model2.fit(X, y)
        
        assert model.model is not None
        assert model2.model is not None
    
    def test_predict_with_nan_input(self, binary_classification_data):
        """Test prediction handles NaN in input gracefully."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X, y = binary_classification_data
        
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32, 16],
            n_epochs=3,
            verbose=False
        )
        model.fit(X, y)
        
        # Create input with NaN values
        X_with_nan = X.copy()
        X_with_nan[0, 0] = np.nan
        X_with_nan[1, 1] = np.inf
        
        # Should not raise error
        proba = model.predict_proba(X_with_nan)
        
        # Results should be finite
        assert np.all(np.isfinite(proba))
        assert proba.shape == (len(X_with_nan), 2)
    
    def test_gradient_accumulation(self, binary_classification_data):
        """Test gradient accumulation."""
        from src.models.deep_learning import DeepLearningClassifier
        
        X, y = binary_classification_data
        
        model = DeepLearningClassifier(
            architecture='mlp',
            hidden_dims=[32, 16],
            n_epochs=3,
            batch_size=16,
            gradient_accumulation_steps=2,
            verbose=False
        )
        model.fit(X, y)
        assert model.model is not None
