"""
Federated learning implementation for privacy-preserving CVD risk prediction.
Simulates distributed training across multiple healthcare institutions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable
from copy import deepcopy
import logging

from .base_model import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FederatedLearning:
    """
    Federated learning coordinator for distributed CVD risk prediction.
    Implements FedAvg algorithm for aggregating model updates.
    """
    
    def __init__(
        self,
        n_clients: int = 10,
        rounds: int = 50,
        fraction_fit: float = 0.5,
        local_epochs: int = 5,
        config: Optional[Dict] = None
    ):
        """
        Initialize federated learning.
        
        Args:
            n_clients: Number of simulated clients (healthcare institutions)
            rounds: Number of federated rounds
            fraction_fit: Fraction of clients to sample each round
            local_epochs: Number of local training epochs per round
            config: Additional configuration
        """
        self.n_clients = n_clients
        self.rounds = rounds
        self.fraction_fit = fraction_fit
        self.local_epochs = local_epochs
        self.config = config or {}
        
        self.global_model = None
        self.client_data = []
        self.history = []
        self.is_fitted = False
    
    def partition_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        partition_type: str = 'iid',
        alpha: float = 0.5
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Partition data among clients.
        
        Args:
            X: Feature array
            y: Target array
            partition_type: 'iid' for uniform, 'non_iid' for shard-based
                heterogeneity, or 'dirichlet' for label-skew drawn from a
                Dirichlet distribution
            alpha: Dirichlet concentration parameter; lower values give more
                label skew. Only used when partition_type='dirichlet'.
        
        Returns:
            List of (X, y) tuples for each client
        """
        n_samples = len(X)
        indices = np.arange(n_samples)
        
        if partition_type == 'iid':
            # Uniform random partition
            np.random.shuffle(indices)
            splits = np.array_split(indices, self.n_clients)
        
        elif partition_type == 'non_iid':
            # Non-IID: each client gets samples with similar labels
            sorted_indices = np.argsort(y)
            
            # Create shards (2 shards per client)
            n_shards = self.n_clients * 2
            shard_size = n_samples // n_shards
            shards = [
                sorted_indices[i * shard_size:(i + 1) * shard_size]
                for i in range(n_shards)
            ]
            
            # Assign 2 random shards to each client
            np.random.shuffle(shards)
            splits = [
                np.concatenate([shards[2 * i], shards[2 * i + 1]])
                for i in range(self.n_clients)
            ]
        
        elif partition_type == 'dirichlet':
            # Label-skew partition (Hsu et al., arXiv:1909.06335): for each
            # class, draw the proportion allocated to each client from a
            # Dirichlet with concentration `alpha`.
            splits = [[] for _ in range(self.n_clients)]
            for cls in np.unique(y):
                cls_idx = indices[y == cls]
                np.random.shuffle(cls_idx)
                proportions = np.random.dirichlet(np.repeat(alpha, self.n_clients))
                cuts = (np.cumsum(proportions) * len(cls_idx)).astype(int)[:-1]
                for c, part in enumerate(np.split(cls_idx, cuts)):
                    splits[c].extend(part.tolist())
            splits = [np.array(sorted(s_), dtype=int) for s_ in splits]

        else:
            raise ValueError(f"Unknown partition type: {partition_type}")
        
        self.client_data = [(X[split], y[split]) for split in splits]
        
        logger.info(f"Partitioned data into {self.n_clients} clients")
        for i, (X_c, y_c) in enumerate(self.client_data):
            pos_rate = y_c.mean() if len(y_c) > 0 else 0
            logger.debug(f"Client {i}: {len(X_c)} samples, {pos_rate:.2%} positive")
        
        return self.client_data
    
    def _create_local_model(self):
        """Create a local model for client training."""
        try:
            import torch
            import torch.nn as nn
            
            input_dim = self.client_data[0][0].shape[1]
            hidden_dims = self.config.get('hidden_layers', [64, 32])
            
            layers = []
            prev_dim = input_dim
            
            for hidden_dim in hidden_dims:
                layers.extend([
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                ])
                prev_dim = hidden_dim
            
            layers.append(nn.Linear(prev_dim, 2))
            
            return nn.Sequential(*layers)
        
        except ImportError:
            # Fallback to sklearn
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(max_iter=1000, random_state=42)
    
    def _get_model_parameters(self, model) -> List[np.ndarray]:
        """Extract model parameters as numpy arrays."""
        try:
            import torch
            if isinstance(model, torch.nn.Module):
                return [p.data.cpu().numpy().copy() for p in model.parameters()]
        except ImportError:
            pass
        
        # Sklearn model
        if hasattr(model, 'coef_'):
            return [model.coef_.copy(), model.intercept_.copy()]
        
        return []
    
    def _set_model_parameters(self, model, parameters: List[np.ndarray]):
        """Set model parameters from numpy arrays."""
        try:
            import torch
            if isinstance(model, torch.nn.Module):
                for p, new_p in zip(model.parameters(), parameters):
                    p.data = torch.FloatTensor(new_p)
                return
        except ImportError:
            pass
        
        # Sklearn model
        if hasattr(model, 'coef_') and len(parameters) >= 2:
            model.coef_ = parameters[0]
            model.intercept_ = parameters[1]
    
    def _train_local_model(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int
    ):
        """Train model locally on client data."""
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
            
            if isinstance(model, torch.nn.Module):
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                model = model.to(device)
                
                X_tensor = torch.FloatTensor(X).to(device)
                y_tensor = torch.LongTensor(y).to(device)
                
                dataset = TensorDataset(X_tensor, y_tensor)
                loader = DataLoader(dataset, batch_size=32, shuffle=True)
                
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                criterion = nn.CrossEntropyLoss()
                
                model.train()
                for _ in range(epochs):
                    for batch_X, batch_y in loader:
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs, batch_y)
                        loss.backward()
                        optimizer.step()
                
                return model
        
        except ImportError:
            pass
        
        # Sklearn fallback
        model.fit(X, y)
        return model
    
    def _aggregate_parameters(
        self,
        client_parameters: List[List[np.ndarray]],
        client_weights: List[float]
    ) -> List[np.ndarray]:
        """Aggregate parameters using weighted average (FedAvg)."""
        n_params = len(client_parameters[0])
        
        aggregated = []
        for i in range(n_params):
            weighted_sum = sum(
                weight * params[i]
                for params, weight in zip(client_parameters, client_weights)
            )
            total_weight = sum(client_weights)
            aggregated.append(weighted_sum / total_weight)
        
        return aggregated
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        partition_type: str = 'iid'
    ) -> 'FederatedLearning':
        """
        Train model using federated learning.
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features
            y_val: Validation labels
            partition_type: Data partition strategy
        
        Returns:
            Self for chaining
        """
        logger.info(f"Starting federated learning with {self.n_clients} clients")
        
        # Partition data
        self.partition_data(X, y, partition_type)
        
        # Initialize global model
        self.global_model = self._create_local_model()
        
        # Federated training rounds
        for round_num in range(self.rounds):
            # Select clients for this round
            n_selected = max(1, int(self.n_clients * self.fraction_fit))
            selected_clients = np.random.choice(
                self.n_clients, n_selected, replace=False
            )
            
            client_parameters = []
            client_weights = []
            
            # Train on selected clients
            for client_id in selected_clients:
                X_client, y_client = self.client_data[client_id]
                
                if len(X_client) == 0:
                    continue
                
                # Create local model with global parameters
                local_model = deepcopy(self.global_model)
                
                # Train locally
                local_model = self._train_local_model(
                    local_model, X_client, y_client, self.local_epochs
                )
                
                # Collect parameters
                params = self._get_model_parameters(local_model)
                if params:
                    client_parameters.append(params)
                    client_weights.append(len(X_client))
            
            # Aggregate parameters
            if client_parameters:
                aggregated_params = self._aggregate_parameters(
                    client_parameters, client_weights
                )
                self._set_model_parameters(self.global_model, aggregated_params)
            
            # Evaluate
            if X_val is not None and y_val is not None and (round_num + 1) % 10 == 0:
                val_auc = self._evaluate_global_model(X_val, y_val)
                logger.info(f"Round {round_num + 1}: Val AUC = {val_auc:.4f}")
                self.history.append({'round': round_num + 1, 'val_auc': val_auc})
        
        self.is_fitted = True
        logger.info("Federated learning completed")
        
        return self
    
    def _evaluate_global_model(self, X: np.ndarray, y: np.ndarray) -> float:
        """Evaluate global model on validation data."""
        from sklearn.metrics import roc_auc_score
        
        proba = self.predict_proba(X)
        return roc_auc_score(y, proba[:, 1])
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if self.global_model is None:
            raise ValueError("Global model is not initialized")
        
        try:
            import torch
            import torch.nn.functional as F
            
            if isinstance(self.global_model, torch.nn.Module):
                self.global_model.eval()
                with torch.no_grad():
                    X_tensor = torch.FloatTensor(X)
                    outputs = self.global_model(X_tensor)
                    proba = F.softmax(outputs, dim=1).numpy()
                return proba
        
        except ImportError:
            pass
        
        # Sklearn fallback
        return self.global_model.predict_proba(X)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        from sklearn.metrics import (
            roc_auc_score, average_precision_score, brier_score_loss
        )
        
        proba = self.predict_proba(X)[:, 1]
        pred = (proba >= 0.5).astype(int)
        
        return {
            'auc_roc': roc_auc_score(y, proba),
            'auc_pr': average_precision_score(y, proba),
            'brier_score': brier_score_loss(y, proba),
            'accuracy': (pred == y).mean(),
        }
    
    def get_training_history(self) -> pd.DataFrame:
        """Get training history as DataFrame."""
        return pd.DataFrame(self.history)


class SecureAggregation:
    """
    Secure aggregation protocol for federated learning.
    Ensures server cannot see individual client updates.
    """
    
    def __init__(self, n_clients: int, threshold: int = None):
        """
        Initialize secure aggregation.
        
        Args:
            n_clients: Number of clients
            threshold: Minimum clients needed for aggregation
        """
        self.n_clients = n_clients
        self.threshold = threshold or (n_clients // 2 + 1)
        self.masks = {}
    
    def generate_masks(self, param_shapes: List[Tuple]) -> Dict[int, List[np.ndarray]]:
        """Generate random masks for each client pair."""
        masks = {i: [] for i in range(self.n_clients)}
        
        for shape in param_shapes:
            for i in range(self.n_clients):
                for j in range(i + 1, self.n_clients):
                    # Generate shared random mask
                    mask = np.random.randn(*shape)
                    
                    if i not in masks:
                        masks[i] = []
                    if j not in masks:
                        masks[j] = []
                    
                    # Client i adds mask, client j subtracts
                    masks[i].append(mask)
                    masks[j].append(-mask)
        
        self.masks = masks
        return masks
    
    def mask_parameters(
        self,
        client_id: int,
        parameters: List[np.ndarray]
    ) -> List[np.ndarray]:
        """Apply masks to client parameters."""
        if client_id not in self.masks:
            return parameters
        
        masked = []
        for param, mask in zip(parameters, self.masks[client_id]):
            masked.append(param + mask)
        
        return masked
    
    def aggregate_masked(
        self,
        masked_parameters: List[List[np.ndarray]],
        client_weights: List[float]
    ) -> List[np.ndarray]:
        """
        Aggregate masked parameters.
        Masks cancel out when all clients participate.
        """
        n_params = len(masked_parameters[0])
        total_weight = sum(client_weights)
        
        aggregated = []
        for i in range(n_params):
            weighted_sum = sum(
                weight * params[i]
                for params, weight in zip(masked_parameters, client_weights)
            )
            aggregated.append(weighted_sum / total_weight)
        
        return aggregated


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
    
    print("\n=== Testing Federated Learning ===")
    fl = FederatedLearning(
        n_clients=5,
        rounds=20,
        fraction_fit=0.6,
        local_epochs=3
    )
    
    fl.fit(X_train, y_train, X_test, y_test, partition_type='iid')
    
    metrics = fl.evaluate(X_test, y_test)
    print(f"\nFinal Test Metrics:")
    print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"  AUC-PR: {metrics['auc_pr']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    
    print("\n=== Testing Non-IID Partition ===")
    fl_noniid = FederatedLearning(n_clients=5, rounds=20)
    fl_noniid.fit(X_train, y_train, X_test, y_test, partition_type='non_iid')
    
    metrics = fl_noniid.evaluate(X_test, y_test)
    print(f"Non-IID Test AUC-ROC: {metrics['auc_roc']:.4f}")
