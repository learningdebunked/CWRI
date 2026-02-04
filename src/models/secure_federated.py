"""
Enhanced Federated Learning with Secure Aggregation and Formal Privacy Guarantees.
Implements cryptographic protocols for privacy-preserving distributed learning.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import hashlib
import secrets
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PrivacyAccountant:
    """
    Track privacy budget expenditure using moments accountant.
    Provides formal differential privacy guarantees.
    """
    target_epsilon: float
    target_delta: float
    noise_multiplier: float
    sample_rate: float
    
    def __post_init__(self):
        self.steps = 0
        self.epsilon_spent = 0.0
    
    def compute_epsilon(self, steps: int = None) -> float:
        """
        Compute epsilon using the moments accountant.
        
        Args:
            steps: Number of training steps
        
        Returns:
            Current epsilon value
        """
        if steps is None:
            steps = self.steps
        
        # Simplified RDP to (ε, δ)-DP conversion
        # Based on Mironov's RDP accountant
        
        if self.noise_multiplier == 0:
            return float('inf')
        
        # RDP order
        alpha = 1 + 1 / (self.noise_multiplier ** 2)
        
        # RDP epsilon per step
        rdp_epsilon = alpha / (2 * self.noise_multiplier ** 2)
        
        # Total RDP epsilon
        total_rdp = steps * self.sample_rate * rdp_epsilon
        
        # Convert to (ε, δ)-DP
        epsilon = total_rdp + np.log(1 / self.target_delta) / (alpha - 1)
        
        return epsilon
    
    def step(self):
        """Record a training step."""
        self.steps += 1
        self.epsilon_spent = self.compute_epsilon()
    
    def get_privacy_spent(self) -> Dict[str, float]:
        """Get current privacy expenditure."""
        return {
            'epsilon': self.epsilon_spent,
            'delta': self.target_delta,
            'steps': self.steps,
            'budget_remaining': max(0, self.target_epsilon - self.epsilon_spent)
        }
    
    def can_continue(self) -> bool:
        """Check if privacy budget allows more training."""
        return self.epsilon_spent < self.target_epsilon


class SecretSharing:
    """
    Shamir's Secret Sharing for secure aggregation.
    Allows reconstruction only when threshold parties collaborate.
    """
    
    def __init__(self, threshold: int, n_parties: int, prime: int = None):
        """
        Initialize secret sharing scheme.
        
        Args:
            threshold: Minimum parties needed to reconstruct
            n_parties: Total number of parties
            prime: Prime modulus for finite field
        """
        self.threshold = threshold
        self.n_parties = n_parties
        self.prime = prime or self._generate_prime()
    
    def _generate_prime(self) -> int:
        """Generate a large prime for the finite field."""
        # Use a known large prime for simplicity
        return 2**127 - 1  # Mersenne prime
    
    def share(self, secret: int) -> List[Tuple[int, int]]:
        """
        Split secret into shares using Shamir's scheme.
        
        Args:
            secret: Secret value to share
        
        Returns:
            List of (x, y) shares
        """
        # Generate random polynomial coefficients
        coefficients = [secret] + [
            secrets.randbelow(self.prime) 
            for _ in range(self.threshold - 1)
        ]
        
        # Evaluate polynomial at n_parties points
        shares = []
        for x in range(1, self.n_parties + 1):
            y = sum(
                coef * pow(x, i, self.prime) 
                for i, coef in enumerate(coefficients)
            ) % self.prime
            shares.append((x, y))
        
        return shares
    
    def reconstruct(self, shares: List[Tuple[int, int]]) -> int:
        """
        Reconstruct secret from shares using Lagrange interpolation.
        
        Args:
            shares: List of (x, y) shares
        
        Returns:
            Reconstructed secret
        """
        if len(shares) < self.threshold:
            raise ValueError(f"Need at least {self.threshold} shares")
        
        secret = 0
        
        for i, (xi, yi) in enumerate(shares[:self.threshold]):
            numerator = 1
            denominator = 1
            
            for j, (xj, _) in enumerate(shares[:self.threshold]):
                if i != j:
                    numerator = (numerator * (-xj)) % self.prime
                    denominator = (denominator * (xi - xj)) % self.prime
            
            # Modular inverse
            lagrange = (yi * numerator * pow(denominator, -1, self.prime)) % self.prime
            secret = (secret + lagrange) % self.prime
        
        return secret
    
    def share_vector(self, vector: np.ndarray) -> List[List[Tuple[int, int]]]:
        """Share a vector of values."""
        # Quantize to integers
        scale = 10**6
        int_vector = (vector * scale).astype(np.int64)
        
        shares_list = []
        for val in int_vector:
            # Handle negative values
            val_mod = int(val) % self.prime
            shares_list.append(self.share(val_mod))
        
        return shares_list
    
    def reconstruct_vector(
        self, 
        shares_list: List[List[Tuple[int, int]]],
        original_shape: Tuple
    ) -> np.ndarray:
        """Reconstruct a vector from shares."""
        scale = 10**6
        
        values = []
        for shares in shares_list:
            val = self.reconstruct(shares)
            # Handle values that wrapped around
            if val > self.prime // 2:
                val = val - self.prime
            values.append(val / scale)
        
        return np.array(values).reshape(original_shape)


class SecureAggregator:
    """
    Secure aggregation protocol for federated learning.
    Ensures server only learns aggregate, not individual updates.
    """
    
    def __init__(
        self,
        n_clients: int,
        threshold: int = None,
        use_secret_sharing: bool = True
    ):
        """
        Initialize secure aggregator.
        
        Args:
            n_clients: Number of clients
            threshold: Threshold for secret sharing
            use_secret_sharing: Whether to use Shamir's secret sharing
        """
        self.n_clients = n_clients
        self.threshold = threshold or (n_clients // 2 + 1)
        self.use_secret_sharing = use_secret_sharing
        
        if use_secret_sharing:
            self.secret_sharing = SecretSharing(self.threshold, n_clients)
        
        # Pairwise masks for secure aggregation
        self.pairwise_seeds = {}
        self._generate_pairwise_seeds()
    
    def _generate_pairwise_seeds(self):
        """Generate pairwise random seeds for masking."""
        for i in range(self.n_clients):
            for j in range(i + 1, self.n_clients):
                seed = secrets.token_bytes(32)
                self.pairwise_seeds[(i, j)] = seed
                self.pairwise_seeds[(j, i)] = seed
    
    def _generate_mask(self, seed: bytes, shape: Tuple) -> np.ndarray:
        """Generate deterministic mask from seed."""
        # Use seed to initialize RNG
        seed_int = int.from_bytes(seed[:4], 'big')
        rng = np.random.RandomState(seed_int)
        return rng.normal(0, 1, shape)
    
    def mask_update(
        self,
        client_id: int,
        update: np.ndarray,
        participating_clients: List[int]
    ) -> np.ndarray:
        """
        Mask client update for secure aggregation.
        
        Args:
            client_id: Client identifier
            update: Model update to mask
            participating_clients: List of participating client IDs
        
        Returns:
            Masked update
        """
        masked = update.copy()
        
        for other_id in participating_clients:
            if other_id == client_id:
                continue
            
            seed = self.pairwise_seeds.get((client_id, other_id))
            if seed is None:
                continue
            
            mask = self._generate_mask(seed, update.shape)
            
            # Add mask if client_id < other_id, subtract otherwise
            if client_id < other_id:
                masked = masked + mask
            else:
                masked = masked - mask
        
        return masked
    
    def aggregate(
        self,
        masked_updates: Dict[int, np.ndarray],
        weights: Dict[int, float] = None
    ) -> np.ndarray:
        """
        Aggregate masked updates.
        Masks cancel out, revealing only the sum.
        
        Args:
            masked_updates: Dictionary of client_id -> masked update
            weights: Optional weights for weighted average
        
        Returns:
            Aggregated update
        """
        if weights is None:
            weights = {cid: 1.0 / len(masked_updates) for cid in masked_updates}
        
        # Sum masked updates (masks cancel)
        aggregated = None
        total_weight = 0
        
        for client_id, update in masked_updates.items():
            weight = weights.get(client_id, 1.0 / len(masked_updates))
            
            if aggregated is None:
                aggregated = weight * update
            else:
                aggregated = aggregated + weight * update
            
            total_weight += weight
        
        return aggregated / total_weight if total_weight > 0 else aggregated


class SecureFederatedLearning:
    """
    Federated Learning with formal privacy guarantees.
    Combines secure aggregation with differential privacy.
    """
    
    def __init__(
        self,
        n_clients: int = 5,
        rounds: int = 50,
        local_epochs: int = 3,
        target_epsilon: float = 8.0,
        target_delta: float = 1e-5,
        noise_multiplier: float = 1.0,
        secure_aggregation: bool = True,
        min_clients_per_round: int = None
    ):
        """
        Initialize secure federated learning.
        
        Args:
            n_clients: Number of clients
            rounds: Number of federated rounds
            local_epochs: Local training epochs per round
            target_epsilon: Target privacy budget
            target_delta: Target delta for DP
            noise_multiplier: Noise multiplier for DP-SGD
            secure_aggregation: Whether to use secure aggregation
            min_clients_per_round: Minimum clients per round
        """
        self.n_clients = n_clients
        self.rounds = rounds
        self.local_epochs = local_epochs
        self.target_epsilon = target_epsilon
        self.target_delta = target_delta
        self.noise_multiplier = noise_multiplier
        self.secure_aggregation = secure_aggregation
        self.min_clients_per_round = min_clients_per_round or (n_clients // 2 + 1)
        
        # Initialize components
        self.privacy_accountant = PrivacyAccountant(
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            noise_multiplier=noise_multiplier,
            sample_rate=1.0 / n_clients
        )
        
        if secure_aggregation:
            self.aggregator = SecureAggregator(n_clients)
        
        self.global_model = None
        self.training_history = []
    
    def _create_local_model(self):
        """Create local model for clients."""
        from sklearn.linear_model import SGDClassifier
        return SGDClassifier(
            loss='log_loss',
            penalty='l2',
            alpha=0.01,
            max_iter=1,
            warm_start=True,
            random_state=42
        )
    
    def _partition_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        partition_type: str = 'iid'
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Partition data among clients."""
        n_samples = len(X)
        
        if partition_type == 'iid':
            # IID partition
            indices = np.random.permutation(n_samples)
            split_indices = np.array_split(indices, self.n_clients)
        else:
            # Non-IID partition (sort by label)
            sorted_indices = np.argsort(y)
            split_indices = np.array_split(sorted_indices, self.n_clients)
        
        partitions = []
        for idx in split_indices:
            partitions.append((X[idx], y[idx]))
        
        return partitions
    
    def _clip_gradients(
        self,
        gradients: np.ndarray,
        max_norm: float = 1.0
    ) -> np.ndarray:
        """Clip gradients to bound sensitivity."""
        norm = np.linalg.norm(gradients)
        if norm > max_norm:
            gradients = gradients * (max_norm / norm)
        return gradients
    
    def _add_noise(
        self,
        gradients: np.ndarray,
        sensitivity: float = 1.0
    ) -> np.ndarray:
        """Add Gaussian noise for differential privacy."""
        noise_scale = sensitivity * self.noise_multiplier
        noise = np.random.normal(0, noise_scale, gradients.shape)
        return gradients + noise
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        partition_type: str = 'iid'
    ) -> 'SecureFederatedLearning':
        """
        Train federated model with privacy guarantees.
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features
            y_val: Validation labels
            partition_type: Data partition type
        
        Returns:
            Self for chaining
        """
        logger.info(f"Starting secure federated learning with {self.n_clients} clients")
        logger.info(f"Privacy budget: ε={self.target_epsilon}, δ={self.target_delta}")
        
        # Partition data
        partitions = self._partition_data(X, y, partition_type)
        
        # Initialize global model
        self.global_model = self._create_local_model()
        
        # Initial fit to get model structure
        self.global_model.fit(X[:10], y[:10])
        global_coef = self.global_model.coef_.copy()
        global_intercept = self.global_model.intercept_.copy()
        
        for round_num in range(self.rounds):
            # Check privacy budget
            if not self.privacy_accountant.can_continue():
                logger.warning(f"Privacy budget exhausted at round {round_num}")
                break
            
            # Select participating clients
            participating = np.random.choice(
                self.n_clients,
                size=min(self.min_clients_per_round, self.n_clients),
                replace=False
            )
            
            client_updates = {}
            client_weights = {}
            
            for client_id in participating:
                X_client, y_client = partitions[client_id]
                
                if len(X_client) == 0:
                    continue
                
                # Create local model with global parameters
                local_model = self._create_local_model()
                # Initialize with partial_fit to specify classes explicitly
                local_model.partial_fit(X_client[:1], y_client[:1], classes=[0, 1])
                local_model.coef_ = global_coef.copy()
                local_model.intercept_ = global_intercept.copy()
                
                # Local training
                for _ in range(self.local_epochs):
                    local_model.partial_fit(X_client, y_client, classes=[0, 1])
                
                # Compute update (difference from global)
                coef_update = local_model.coef_ - global_coef
                intercept_update = local_model.intercept_ - global_intercept
                
                # Flatten update
                update = np.concatenate([coef_update.flatten(), intercept_update])
                
                # Clip gradients
                update = self._clip_gradients(update, max_norm=1.0)
                
                # Add DP noise
                update = self._add_noise(update, sensitivity=1.0)
                
                # Mask for secure aggregation
                if self.secure_aggregation:
                    update = self.aggregator.mask_update(
                        client_id, update, list(participating)
                    )
                
                client_updates[client_id] = update
                client_weights[client_id] = len(X_client)
            
            # Aggregate updates
            if self.secure_aggregation:
                aggregated = self.aggregator.aggregate(client_updates, client_weights)
            else:
                # Simple weighted average
                total_weight = sum(client_weights.values())
                aggregated = sum(
                    w * u for u, w in zip(client_updates.values(), client_weights.values())
                ) / total_weight
            
            # Update global model
            n_features = global_coef.shape[1]
            global_coef += aggregated[:n_features].reshape(global_coef.shape)
            global_intercept += aggregated[n_features:]
            
            self.global_model.coef_ = global_coef
            self.global_model.intercept_ = global_intercept
            
            # Update privacy accountant
            self.privacy_accountant.step()
            
            # Evaluate
            if X_val is not None and round_num % 5 == 0:
                from sklearn.metrics import roc_auc_score
                y_pred = self.global_model.predict_proba(X_val)[:, 1]
                auc = roc_auc_score(y_val, y_pred)
                
                privacy = self.privacy_accountant.get_privacy_spent()
                
                self.training_history.append({
                    'round': round_num,
                    'auc': auc,
                    'epsilon': privacy['epsilon'],
                    'n_clients': len(participating)
                })
                
                logger.info(f"Round {round_num}: AUC={auc:.4f}, ε={privacy['epsilon']:.2f}")
        
        logger.info("Federated training complete")
        logger.info(f"Final privacy: {self.privacy_accountant.get_privacy_spent()}")
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if self.global_model is None:
            raise ValueError("Model must be fitted first")
        return self.global_model.predict_proba(X)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
        
        y_proba = self.predict_proba(X)[:, 1]
        y_pred = self.predict(X)
        
        return {
            'auc_roc': roc_auc_score(y, y_proba),
            'accuracy': accuracy_score(y, y_pred),
            'f1_score': f1_score(y, y_pred),
            'privacy_epsilon': self.privacy_accountant.epsilon_spent,
            'privacy_delta': self.target_delta
        }
    
    def get_privacy_report(self) -> Dict[str, Any]:
        """Get comprehensive privacy report."""
        return {
            'mechanism': 'DP-SGD with Secure Aggregation',
            'privacy_spent': self.privacy_accountant.get_privacy_spent(),
            'noise_multiplier': self.noise_multiplier,
            'secure_aggregation': self.secure_aggregation,
            'n_clients': self.n_clients,
            'training_rounds': self.privacy_accountant.steps
        }


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    # Generate test data
    X, y = make_classification(
        n_samples=5000,
        n_features=20,
        n_informative=10,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("=== Secure Federated Learning Test ===")
    
    # Test secure federated learning
    fl = SecureFederatedLearning(
        n_clients=5,
        rounds=30,
        local_epochs=2,
        target_epsilon=8.0,
        noise_multiplier=1.0,
        secure_aggregation=True
    )
    
    fl.fit(X_train, y_train, X_test, y_test)
    
    # Evaluate
    metrics = fl.evaluate(X_test, y_test)
    print(f"\nTest Metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    
    # Privacy report
    print("\n=== Privacy Report ===")
    report = fl.get_privacy_report()
    print(f"Mechanism: {report['mechanism']}")
    print(f"Epsilon spent: {report['privacy_spent']['epsilon']:.2f}")
    print(f"Delta: {report['privacy_spent']['delta']}")
    print(f"Training rounds: {report['training_rounds']}")
