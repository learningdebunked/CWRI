"""
Differential privacy models for privacy-preserving CVD risk prediction.
Implements DP-SGD training using Opacus for PyTorch models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging

from .base_model import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DPModel(BaseModel):
    """
    Differentially private neural network for CVD risk prediction.
    Uses DP-SGD (Differentially Private Stochastic Gradient Descent).
    """
    
    DEFAULT_CONFIG = {
        'hidden_layers': [128, 64, 32],
        'dropout': 0.3,
        'learning_rate': 0.001,
        'batch_size': 256,
        'epochs': 50,
        'epsilon': 1.0,  # Privacy budget
        'delta': 1e-5,   # Privacy parameter
        'max_grad_norm': 1.0,  # Gradient clipping
    }
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize DP model.
        
        Args:
            config: Model configuration
        """
        super().__init__(config)
        self.params = self.DEFAULT_CONFIG.copy()
        if config:
            self.params.update(config)
        
        self.device = None
        self.privacy_engine = None
        self.epsilon_spent = 0.0
        
        self._check_dependencies()
    
    def _check_dependencies(self):
        """Check if required dependencies are available."""
        self.torch_available = False
        self.opacus_available = False
        
        try:
            import torch
            self.torch_available = True
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        except ImportError:
            logger.warning("PyTorch not installed. DP model will use fallback.")
        
        try:
            import opacus
            self.opacus_available = True
        except ImportError:
            logger.warning("Opacus not installed. Using non-private training.")
    
    def _build_model(self, input_dim: int):
        """Build the neural network architecture."""
        import torch
        import torch.nn as nn
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in self.params['hidden_layers']:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.params['dropout']),
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 2))  # Binary classification
        
        self.model = nn.Sequential(*layers).to(self.device)
        return self.model
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> 'DPModel':
        """
        Fit the model with differential privacy.
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features
            y_val: Validation labels
        
        Returns:
            Self for chaining
        """
        if not self.torch_available:
            logger.warning("PyTorch not available. Using sklearn fallback.")
            return self._fit_fallback(X, y)
        
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        
        logger.info(f"Training DP model with epsilon={self.params['epsilon']}")
        
        # Build model
        self._build_model(X.shape[1])
        
        # Prepare data
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(
            dataset,
            batch_size=self.params['batch_size'],
            shuffle=True
        )
        
        # Optimizer and loss
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.params['learning_rate']
        )
        criterion = nn.CrossEntropyLoss()
        
        # Apply differential privacy if available
        if self.opacus_available:
            from opacus import PrivacyEngine
            
            privacy_engine = PrivacyEngine()
            
            self.model, optimizer, dataloader = privacy_engine.make_private_with_epsilon(
                module=self.model,
                optimizer=optimizer,
                data_loader=dataloader,
                epochs=self.params['epochs'],
                target_epsilon=self.params['epsilon'],
                target_delta=self.params['delta'],
                max_grad_norm=self.params['max_grad_norm'],
            )
            
            self.privacy_engine = privacy_engine
            logger.info("Differential privacy enabled")
        else:
            logger.warning("Training without differential privacy")
        
        # Training loop
        self.model.train()
        best_val_auc = 0
        patience = 10
        patience_counter = 0
        
        for epoch in range(self.params['epochs']):
            epoch_loss = 0
            n_batches = 0
            
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                n_batches += 1
            
            avg_loss = epoch_loss / n_batches
            
            # Validation
            if X_val is not None and y_val is not None:
                val_metrics = self.evaluate(X_val, y_val)
                val_auc = val_metrics['auc_roc']
                
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if (epoch + 1) % 10 == 0:
                    logger.info(
                        f"Epoch {epoch + 1}: Loss={avg_loss:.4f}, "
                        f"Val AUC={val_auc:.4f}"
                    )
                
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break
            else:
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch + 1}: Loss={avg_loss:.4f}")
        
        # Get final privacy spent
        if self.privacy_engine is not None:
            self.epsilon_spent = self.privacy_engine.get_epsilon(self.params['delta'])
            logger.info(f"Final epsilon spent: {self.epsilon_spent:.2f}")
        
        self.is_fitted = True
        return self
    
    def _fit_fallback(self, X: np.ndarray, y: np.ndarray) -> 'DPModel':
        """Fallback training using sklearn when PyTorch is not available."""
        from sklearn.neural_network import MLPClassifier
        
        hidden_layer_sizes = tuple(self.params['hidden_layers'])
        
        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=self.params['epochs'],
            random_state=42,
            early_stopping=True,
            validation_fraction=0.15
        )
        
        self.model.fit(X, y)
        self.is_fitted = True
        
        logger.info("Trained fallback MLP model (no differential privacy)")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if not self.torch_available:
            return self.model.predict_proba(X)
        
        import torch
        import torch.nn.functional as F
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            outputs = self.model(X_tensor)
            proba = F.softmax(outputs, dim=1).cpu().numpy()
        
        return proba
    
    def get_privacy_spent(self) -> Dict[str, float]:
        """Get the privacy budget spent during training."""
        return {
            'epsilon': self.epsilon_spent,
            'delta': self.params['delta'],
            'target_epsilon': self.params['epsilon']
        }
    
    def _clone(self) -> 'DPModel':
        """Create a clone of this model."""
        return DPModel(config=self.params.copy())


class DPGradientBoosting(BaseModel):
    """
    Differentially private gradient boosting using output perturbation.
    Adds calibrated noise to predictions for privacy guarantees.
    """
    
    def __init__(
        self,
        epsilon: float = 1.0,
        config: Optional[Dict] = None
    ):
        """
        Initialize DP gradient boosting.
        
        Args:
            epsilon: Privacy budget
            config: Model configuration
        """
        super().__init__(config)
        self.epsilon = epsilon
        self.sensitivity = 1.0  # Sensitivity of the output
        
        from .gradient_boosting import GradientBoostingModel
        self.base_model = GradientBoostingModel(config=config)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'DPGradientBoosting':
        """Fit the base model."""
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict with noise for privacy."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probabilities with Laplace noise for differential privacy.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        base_proba = self.base_model.predict_proba(X)
        
        # Add Laplace noise for differential privacy
        scale = self.sensitivity / self.epsilon
        noise = np.random.laplace(0, scale, base_proba.shape)
        
        noisy_proba = base_proba + noise
        
        # Clip to valid probability range
        noisy_proba = np.clip(noisy_proba, 1e-10, 1)
        
        # Renormalize
        row_sums = noisy_proba.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)  # Avoid division by zero
        noisy_proba = noisy_proba / row_sums
        
        # Handle any remaining NaN values
        noisy_proba = np.nan_to_num(noisy_proba, nan=0.5)
        
        return noisy_proba
    
    def _clone(self) -> 'DPGradientBoosting':
        """Create a clone of this model."""
        return DPGradientBoosting(
            epsilon=self.epsilon,
            config=self.config.copy()
        )


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    # Generate synthetic data
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("\n=== Testing DP Neural Network ===")
    dp_model = DPModel(config={'epsilon': 2.0, 'epochs': 30})
    dp_model.fit(X_train, y_train, X_test, y_test)
    
    metrics = dp_model.evaluate(X_test, y_test)
    print(f"Test AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"Privacy spent: {dp_model.get_privacy_spent()}")
    
    print("\n=== Testing DP Gradient Boosting ===")
    dp_gb = DPGradientBoosting(epsilon=1.0)
    dp_gb.fit(X_train, y_train)
    
    metrics = dp_gb.evaluate(X_test, y_test)
    print(f"Test AUC-ROC: {metrics['auc_roc']:.4f}")
