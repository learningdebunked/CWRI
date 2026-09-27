"""
Deep Learning Models for CVD Risk Prediction.
Implements MLP, TabNet, and Transformer-based architectures for tabular data.
Includes attention mechanisms for interpretable feature importance.

Numerical Stability Features:
- Gradient clipping to prevent exploding gradients
- Overflow protection with safe mathematical operations
- NaN/Inf detection and handling
- Mixed precision training support
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check for PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not installed. Install with: pip install torch")


# Numerical stability constants
EPS = 1e-8  # Small epsilon for numerical stability
MAX_EXP = 88.0  # Maximum safe exponent for float32 (prevents overflow)
MIN_PROB = 1e-7  # Minimum probability to avoid log(0)
MAX_PROB = 1 - 1e-7  # Maximum probability


def safe_exp(x: np.ndarray) -> np.ndarray:
    """Safe exponential that prevents overflow."""
    return np.exp(np.clip(x, -MAX_EXP, MAX_EXP))


def safe_log(x: np.ndarray) -> np.ndarray:
    """Safe logarithm that prevents log(0)."""
    return np.log(np.clip(x, MIN_PROB, None))


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Safe division that prevents division by zero."""
    return numerator / np.maximum(denominator, EPS)


def clip_probabilities(proba: np.ndarray) -> np.ndarray:
    """Clip probabilities to valid range [MIN_PROB, MAX_PROB]."""
    return np.clip(proba, MIN_PROB, MAX_PROB)


if TORCH_AVAILABLE:
    
    def safe_exp_torch(x: torch.Tensor) -> torch.Tensor:
        """Safe exponential for PyTorch tensors."""
        return torch.exp(torch.clamp(x, -MAX_EXP, MAX_EXP))
    
    def safe_log_torch(x: torch.Tensor) -> torch.Tensor:
        """Safe logarithm for PyTorch tensors."""
        return torch.log(torch.clamp(x, MIN_PROB, None))
    
    def check_tensor_health(tensor: torch.Tensor, name: str = "tensor") -> bool:
        """Check if tensor contains NaN or Inf values."""
        has_nan = torch.isnan(tensor).any().item()
        has_inf = torch.isinf(tensor).any().item()
        if has_nan or has_inf:
            logger.warning(f"Numerical instability detected in {name}: NaN={has_nan}, Inf={has_inf}")
            return False
        return True
    
    class NumericallyStableBCELoss(nn.Module):
        """
        Numerically stable Binary Cross Entropy Loss.
        Clips predictions to avoid log(0) and handles edge cases.
        """
        
        def __init__(self, reduction: str = 'mean', pos_weight: float = 1.0):
            super().__init__()
            self.reduction = reduction
            self.pos_weight = pos_weight

        def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            # Clip predictions to avoid log(0)
            pred = torch.clamp(pred, MIN_PROB, MAX_PROB)

            # Compute BCE: -[w*y*log(p) + (1-y)*log(1-p)], w = positive-class weight
            loss = (-self.pos_weight * target * safe_log_torch(pred)
                    - (1 - target) * safe_log_torch(1 - pred))
            
            if self.reduction == 'mean':
                return loss.mean()
            elif self.reduction == 'sum':
                return loss.sum()
            return loss
    
    class GradientMonitor:
        """
        Monitor gradient statistics during training.
        Helps detect gradient explosion or vanishing.
        """
        
        def __init__(self, model: nn.Module, log_interval: int = 100):
            self.model = model
            self.log_interval = log_interval
            self.step_count = 0
            self.grad_history = []
        
        def check_gradients(self) -> Dict[str, float]:
            """Check gradient statistics."""
            total_norm = 0.0
            max_grad = 0.0
            min_grad = float('inf')
            nan_count = 0
            inf_count = 0
            
            for p in self.model.parameters():
                if p.grad is not None:
                    grad = p.grad.data
                    param_norm = grad.norm(2).item()
                    total_norm += param_norm ** 2
                    
                    grad_abs = grad.abs()
                    max_grad = max(max_grad, grad_abs.max().item())
                    min_grad = min(min_grad, grad_abs.min().item())
                    
                    nan_count += torch.isnan(grad).sum().item()
                    inf_count += torch.isinf(grad).sum().item()
            
            total_norm = total_norm ** 0.5
            
            stats = {
                'total_norm': total_norm,
                'max_grad': max_grad,
                'min_grad': min_grad if min_grad != float('inf') else 0.0,
                'nan_count': nan_count,
                'inf_count': inf_count
            }
            
            self.step_count += 1
            self.grad_history.append(stats)
            
            if self.step_count % self.log_interval == 0:
                logger.debug(f"Gradient stats: norm={total_norm:.4f}, max={max_grad:.4f}")
            
            return stats
        
        def has_anomaly(self) -> bool:
            """Check if gradients have anomalies (NaN/Inf)."""
            if not self.grad_history:
                return False
            latest = self.grad_history[-1]
            return latest['nan_count'] > 0 or latest['inf_count'] > 0
    
    class AttentionLayer(nn.Module):
        """
        Attention mechanism for feature importance.
        Learns which features are most relevant for prediction.
        """
        
        def __init__(self, input_dim: int, attention_dim: int = 64):
            super().__init__()
            self.attention = nn.Sequential(
                nn.Linear(input_dim, attention_dim),
                nn.Tanh(),
                nn.Linear(attention_dim, input_dim),
                nn.Softmax(dim=-1)
            )
        
        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Apply attention to input features.
            
            Returns:
                Tuple of (weighted features, attention weights)
            """
            attention_weights = self.attention(x)
            weighted_features = x * attention_weights
            return weighted_features, attention_weights
    
    
    class MLPBlock(nn.Module):
        """MLP block with batch norm, dropout, and residual connection."""
        
        def __init__(
            self,
            input_dim: int,
            output_dim: int,
            dropout: float = 0.3,
            use_batch_norm: bool = True,
            use_residual: bool = True
        ):
            super().__init__()
            self.use_residual = use_residual and (input_dim == output_dim)
            
            layers = [nn.Linear(input_dim, output_dim)]
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(output_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            
            self.block = nn.Sequential(*layers)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.block(x)
            if self.use_residual:
                out = out + x
            return out
    
    
    class CVDMLPModel(nn.Module):
        """
        Multi-Layer Perceptron for CVD risk prediction.
        Includes attention mechanism for feature importance.
        """
        
        def __init__(
            self,
            input_dim: int,
            hidden_dims: List[int] = [256, 128, 64],
            dropout: float = 0.3,
            use_attention: bool = True,
            use_batch_norm: bool = True
        ):
            super().__init__()
            
            self.use_attention = use_attention
            
            # Attention layer
            if use_attention:
                self.attention = AttentionLayer(input_dim, attention_dim=64)
            
            # Build MLP layers
            layers = []
            prev_dim = input_dim
            
            for hidden_dim in hidden_dims:
                layers.append(MLPBlock(
                    prev_dim, hidden_dim, dropout, use_batch_norm, use_residual=False
                ))
                prev_dim = hidden_dim
            
            self.mlp = nn.Sequential(*layers)
            
            # Output layer
            self.output = nn.Linear(prev_dim, 1)
            
            self.attention_weights = None
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Apply attention
            if self.use_attention:
                x, self.attention_weights = self.attention(x)
            
            # MLP forward
            x = self.mlp(x)
            
            # Output
            return torch.sigmoid(self.output(x))
        
        def get_attention_weights(self) -> Optional[torch.Tensor]:
            """Get the last computed attention weights."""
            return self.attention_weights
    
    
    class GatedLinearUnit(nn.Module):
        """Gated Linear Unit for TabNet."""
        
        def __init__(self, input_dim: int, output_dim: int):
            super().__init__()
            self.fc = nn.Linear(input_dim, output_dim * 2)
            self.bn = nn.BatchNorm1d(output_dim * 2)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.fc(x)
            x = self.bn(x)
            x1, x2 = x.chunk(2, dim=-1)
            return x1 * torch.sigmoid(x2)
    
    
    class FeatureTransformer(nn.Module):
        """Feature transformer block for TabNet."""
        
        def __init__(
            self,
            input_dim: int,
            output_dim: int,
            shared_layers: nn.ModuleList = None,
            n_independent: int = 2,
            virtual_batch_size: int = 128
        ):
            super().__init__()
            
            self.shared_layers = shared_layers
            self.n_independent = n_independent
            
            # Independent layers
            self.independent_layers = nn.ModuleList([
                GatedLinearUnit(
                    input_dim if (i == 0 and shared_layers is None) else output_dim,
                    output_dim
                )
                for i in range(n_independent)
            ])
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Apply shared layers if provided
            if self.shared_layers is not None:
                for layer in self.shared_layers:
                    x = layer(x)
            
            # Apply independent layers
            for layer in self.independent_layers:
                x = layer(x)
            
            return x
    
    
    class TabNetModel(nn.Module):
        """
        TabNet architecture for tabular data.
        Uses sequential attention for feature selection at each decision step.
        
        Reference: Arik & Pfister, "TabNet: Attentive Interpretable Tabular Learning"
        """
        
        def __init__(
            self,
            input_dim: int,
            output_dim: int = 1,
            n_d: int = 64,
            n_a: int = 64,
            n_steps: int = 5,
            gamma: float = 1.5,
            n_independent: int = 2,
            n_shared: int = 2,
            momentum: float = 0.02,
            mask_type: str = "sparsemax"
        ):
            """
            Initialize TabNet.
            
            Args:
                input_dim: Number of input features
                output_dim: Number of output classes (1 for binary)
                n_d: Dimension of decision layer
                n_a: Dimension of attention layer
                n_steps: Number of decision steps
                gamma: Coefficient for feature reusage
                n_independent: Number of independent GLU layers
                n_shared: Number of shared GLU layers
                momentum: Batch normalization momentum
                mask_type: Type of mask ("sparsemax" or "softmax")
            """
            super().__init__()
            
            self.input_dim = input_dim
            self.n_d = n_d
            self.n_a = n_a
            self.n_steps = n_steps
            self.gamma = gamma
            
            # Initial batch normalization
            self.initial_bn = nn.BatchNorm1d(input_dim, momentum=momentum)
            
            # Shared layers across steps
            self.shared_layers = nn.ModuleList([
                GatedLinearUnit(input_dim if i == 0 else n_d + n_a, n_d + n_a)
                for i in range(n_shared)
            ])
            
            # Step-specific layers
            self.step_transformers = nn.ModuleList([
                FeatureTransformer(
                    input_dim if i == 0 else n_d + n_a,
                    n_d + n_a,
                    self.shared_layers,
                    n_independent
                )
                for i in range(n_steps)
            ])
            
            # Attention transformers
            self.attention_transformers = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(n_a, input_dim),
                    nn.BatchNorm1d(input_dim, momentum=momentum)
                )
                for _ in range(n_steps)
            ])
            
            # Final mapping
            self.final_mapping = nn.Linear(n_d, output_dim)
            
            # Store masks for interpretability
            self.masks = []
            self.attention_weights = None
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch_size = x.shape[0]
            
            # Initial processing
            x = self.initial_bn(x)
            
            # Initialize
            prior_scales = torch.ones(batch_size, self.input_dim, device=x.device)
            output_aggregate = torch.zeros(batch_size, self.n_d, device=x.device)
            
            self.masks = []
            total_entropy = 0
            
            for step in range(self.n_steps):
                # Feature transformer
                h = self.step_transformers[step](x if step == 0 else masked_x)
                
                # Split into decision and attention parts
                d, a = h[:, :self.n_d], h[:, self.n_d:]
                
                # Aggregate decision
                output_aggregate = output_aggregate + F.relu(d)
                
                # Compute attention mask for next step
                if step < self.n_steps - 1:
                    a_transform = self.attention_transformers[step](a)
                    mask = F.softmax(a_transform * prior_scales, dim=-1)
                    
                    self.masks.append(mask)
                    
                    # Update prior scales
                    prior_scales = prior_scales * (self.gamma - mask)
                    
                    # Apply mask
                    masked_x = mask * x
            
            # Aggregate attention weights
            if self.masks:
                self.attention_weights = torch.stack(self.masks, dim=1).mean(dim=1)
            
            # Final output
            out = self.final_mapping(output_aggregate)
            return torch.sigmoid(out)
        
        def get_attention_weights(self) -> Optional[torch.Tensor]:
            """Get aggregated attention weights for feature importance."""
            return self.attention_weights
        
        def get_step_masks(self) -> List[torch.Tensor]:
            """Get masks from each decision step."""
            return self.masks
    
    
    class TransformerBlock(nn.Module):
        """Transformer block for tabular data."""
        
        def __init__(
            self,
            d_model: int,
            n_heads: int = 4,
            d_ff: int = 256,
            dropout: float = 0.1
        ):
            super().__init__()
            
            self.attention = nn.MultiheadAttention(
                d_model, n_heads, dropout=dropout, batch_first=True
            )
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            
            self.ff = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout)
            )
        
        def forward(
            self, 
            x: torch.Tensor,
            return_attention: bool = False
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            # Self-attention
            attn_out, attn_weights = self.attention(x, x, x)
            x = self.norm1(x + attn_out)
            
            # Feed-forward
            ff_out = self.ff(x)
            x = self.norm2(x + ff_out)
            
            if return_attention:
                return x, attn_weights
            return x, None
    
    
    class TabularTransformer(nn.Module):
        """
        Transformer architecture for tabular data (FT-Transformer style).
        Treats each feature as a token with learned embeddings.
        
        Reference: Gorishniy et al., "Revisiting Deep Learning Models for Tabular Data"
        """
        
        def __init__(
            self,
            input_dim: int,
            d_model: int = 64,
            n_heads: int = 4,
            n_layers: int = 3,
            d_ff: int = 256,
            dropout: float = 0.1,
            use_cls_token: bool = True
        ):
            """
            Initialize Tabular Transformer.
            
            Args:
                input_dim: Number of input features
                d_model: Dimension of model
                n_heads: Number of attention heads
                n_layers: Number of transformer layers
                d_ff: Dimension of feed-forward layer
                dropout: Dropout rate
                use_cls_token: Whether to use CLS token for classification
            """
            super().__init__()
            
            self.input_dim = input_dim
            self.d_model = d_model
            self.use_cls_token = use_cls_token
            
            # Feature embeddings (one per feature)
            self.feature_embeddings = nn.ModuleList([
                nn.Linear(1, d_model) for _ in range(input_dim)
            ])
            
            # CLS token
            if use_cls_token:
                self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
            
            # Positional encoding (learnable)
            n_tokens = input_dim + (1 if use_cls_token else 0)
            self.pos_encoding = nn.Parameter(torch.randn(1, n_tokens, d_model))
            
            # Transformer layers
            self.transformer_layers = nn.ModuleList([
                TransformerBlock(d_model, n_heads, d_ff, dropout)
                for _ in range(n_layers)
            ])
            
            # Output head
            self.output_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 1)
            )
            
            self.attention_weights = None
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch_size = x.shape[0]
            
            # Embed each feature separately
            embedded = []
            for i in range(self.input_dim):
                feat = x[:, i:i+1]  # (batch, 1)
                emb = self.feature_embeddings[i](feat)  # (batch, d_model)
                embedded.append(emb.unsqueeze(1))  # (batch, 1, d_model)
            
            x = torch.cat(embedded, dim=1)  # (batch, n_features, d_model)
            
            # Add CLS token
            if self.use_cls_token:
                cls_tokens = self.cls_token.expand(batch_size, -1, -1)
                x = torch.cat([cls_tokens, x], dim=1)
            
            # Add positional encoding
            x = x + self.pos_encoding
            
            # Apply transformer layers
            all_attention = []
            for layer in self.transformer_layers:
                x, attn = layer(x, return_attention=True)
                if attn is not None:
                    all_attention.append(attn)
            
            # Store attention weights
            if all_attention:
                self.attention_weights = torch.stack(all_attention, dim=1).mean(dim=1)
            
            # Use CLS token or mean pooling for classification
            if self.use_cls_token:
                cls_output = x[:, 0]
            else:
                cls_output = x.mean(dim=1)
            
            return torch.sigmoid(self.output_head(cls_output))
        
        def get_attention_weights(self) -> Optional[torch.Tensor]:
            """Get attention weights for interpretability."""
            return self.attention_weights


class DeepLearningClassifier(BaseEstimator, ClassifierMixin):
    """
    Sklearn-compatible wrapper for deep learning models.
    Supports MLP, TabNet, and Transformer architectures.
    
    Numerical Stability Features:
    - Configurable gradient clipping (max_grad_norm)
    - NaN/Inf detection and recovery
    - Numerically stable loss function
    - Gradient monitoring for debugging
    """
    
    SUPPORTED_ARCHITECTURES = ['mlp', 'tabnet', 'transformer']
    
    def __init__(
        self,
        architecture: str = 'mlp',
        hidden_dims: List[int] = [256, 128, 64],
        n_epochs: int = 100,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        dropout: float = 0.3,
        early_stopping_patience: int = 10,
        use_attention: bool = True,
        device: str = 'auto',
        random_state: int = 42,
        verbose: bool = True,
        max_grad_norm: float = 1.0,
        use_stable_loss: bool = True,
        detect_anomaly: bool = False,
        gradient_accumulation_steps: int = 1,
        pos_weight: float = 1.0
    ):
        """
        Initialize deep learning classifier.
        
        Args:
            architecture: Model architecture ('mlp', 'tabnet', 'transformer')
            hidden_dims: Hidden layer dimensions (for MLP)
            n_epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            weight_decay: L2 regularization
            dropout: Dropout rate
            early_stopping_patience: Patience for early stopping
            use_attention: Whether to use attention mechanism
            device: Device ('cpu', 'cuda', or 'auto')
            random_state: Random seed
            verbose: Whether to print training progress
            max_grad_norm: Maximum gradient norm for clipping (prevents exploding gradients)
            use_stable_loss: Use numerically stable BCE loss
            detect_anomaly: Enable PyTorch anomaly detection (slower, for debugging)
            gradient_accumulation_steps: Accumulate gradients over N steps (for larger effective batch)
            pos_weight: Loss weight on the positive class (1.0 = unweighted)
        """
        self.architecture = architecture
        self.hidden_dims = hidden_dims
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.early_stopping_patience = early_stopping_patience
        self.use_attention = use_attention
        self.device = device
        self.random_state = random_state
        self.verbose = verbose
        self.max_grad_norm = max_grad_norm
        self.use_stable_loss = use_stable_loss
        self.detect_anomaly = detect_anomaly
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.pos_weight = pos_weight
        
        self.model = None
        self.scaler = StandardScaler()
        self.classes_ = np.array([0, 1])
        self.feature_importances_ = None
        self.training_history = []
        self.gradient_monitor = None
    
    def _get_device(self) -> str:
        """Get the device to use."""
        if self.device == 'auto':
            return 'cuda' if TORCH_AVAILABLE and torch.cuda.is_available() else 'cpu'
        return self.device
    
    def _create_model(self, input_dim: int) -> nn.Module:
        """Create the neural network model."""
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for deep learning models")
        
        if self.architecture == 'mlp':
            return CVDMLPModel(
                input_dim=input_dim,
                hidden_dims=self.hidden_dims,
                dropout=self.dropout,
                use_attention=self.use_attention
            )
        elif self.architecture == 'tabnet':
            return TabNetModel(
                input_dim=input_dim,
                n_d=64,
                n_a=64,
                n_steps=5,
                gamma=1.5
            )
        elif self.architecture == 'transformer':
            return TabularTransformer(
                input_dim=input_dim,
                d_model=64,
                n_heads=4,
                n_layers=3,
                dropout=self.dropout
            )
        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None
    ) -> 'DeepLearningClassifier':
        """
        Fit the model.
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
        
        Returns:
            Self for chaining
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for deep learning models")
        
        # Set random seed
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        
        device = self._get_device()
        logger.info(f"Training {self.architecture} on {device}")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Create validation set if not provided
        if X_val is None:
            X_train, X_val, y_train, y_val = train_test_split(
                X_scaled, y, test_size=0.15, random_state=self.random_state, stratify=y
            )
        else:
            X_train, y_train = X_scaled, y
            X_val = self.scaler.transform(X_val)
        
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train).to(device)
        y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        y_val_t = torch.FloatTensor(y_val).unsqueeze(1).to(device)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )
        
        # Create model
        self.model = self._create_model(X_train.shape[1]).to(device)
        
        # Initialize gradient monitor for debugging
        self.gradient_monitor = GradientMonitor(self.model) if TORCH_AVAILABLE else None
        
        # Optimizer and loss
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        # Use numerically stable loss if configured
        if self.use_stable_loss:
            criterion = NumericallyStableBCELoss(pos_weight=self.pos_weight)
        else:
            criterion = nn.BCELoss()
        
        # Enable anomaly detection for debugging (slower)
        if self.detect_anomaly:
            torch.autograd.set_detect_anomaly(True)
            logger.info("Anomaly detection enabled (training will be slower)")
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        nan_recovery_count = 0
        max_nan_recoveries = 3
        
        for epoch in range(self.n_epochs):
            # Training
            self.model.train()
            train_loss = 0
            batch_count = 0
            
            for batch_idx, (batch_X, batch_y) in enumerate(train_loader):
                # Check input health
                if not check_tensor_health(batch_X, "input") or not check_tensor_health(batch_y, "target"):
                    logger.warning(f"Skipping batch {batch_idx} due to invalid input")
                    continue
                
                # Gradient accumulation: only zero grad at accumulation boundaries
                if batch_idx % self.gradient_accumulation_steps == 0:
                    optimizer.zero_grad()
                
                outputs = self.model(batch_X)
                
                # Check output health
                if not check_tensor_health(outputs, "output"):
                    logger.warning(f"NaN/Inf detected in output at batch {batch_idx}")
                    nan_recovery_count += 1
                    if nan_recovery_count > max_nan_recoveries:
                        logger.error("Too many NaN recoveries, stopping training")
                        break
                    # Skip this batch and continue
                    continue
                
                loss = criterion(outputs, batch_y)
                
                # Scale loss for gradient accumulation
                loss = loss / self.gradient_accumulation_steps
                loss.backward()
                
                # Only step optimizer at accumulation boundaries
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    # Monitor gradients before clipping
                    if self.gradient_monitor:
                        grad_stats = self.gradient_monitor.check_gradients()
                        if self.gradient_monitor.has_anomaly():
                            logger.warning(f"Gradient anomaly at epoch {epoch+1}, batch {batch_idx}")
                    
                    # Gradient clipping with configurable max norm
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.max_grad_norm
                    )
                    
                    # Log if gradients were significantly clipped
                    if grad_norm > self.max_grad_norm * 2:
                        logger.debug(f"Large gradient norm clipped: {grad_norm:.4f} -> {self.max_grad_norm}")
                    
                    optimizer.step()
                
                train_loss += loss.item() * self.gradient_accumulation_steps
                batch_count += 1
            
            if batch_count == 0:
                logger.error("No valid batches in epoch, stopping")
                break
                
            train_loss /= batch_count
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_t)
                val_loss = criterion(val_outputs, y_val_t).item()
                
                # Calculate AUC
                val_proba = val_outputs.cpu().numpy()
                from sklearn.metrics import roc_auc_score
                val_auc = roc_auc_score(y_val, val_proba)
            
            scheduler.step(val_loss)
            
            self.training_history.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_auc': val_auc
            })
            
            if self.verbose and (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, "
                          f"val_loss={val_loss:.4f}, val_auc={val_auc:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        # Extract feature importances from attention
        self._extract_feature_importances(X_train_t)
        
        return self
    
    def _extract_feature_importances(self, X: torch.Tensor):
        """Extract feature importances from attention weights."""
        self.model.eval()
        with torch.no_grad():
            _ = self.model(X[:min(1000, len(X))])
            attention = self.model.get_attention_weights()
            
            if attention is not None:
                self.feature_importances_ = attention.mean(dim=0).cpu().numpy()
                
                # Handle different attention shapes
                if len(self.feature_importances_.shape) > 1:
                    self.feature_importances_ = self.feature_importances_.mean(axis=0)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities with numerical stability.
        
        Includes overflow protection and NaN handling.
        """
        if self.model is None:
            raise ValueError("Model must be fitted first")
        
        device = self._get_device()
        
        # Handle potential NaN/Inf in input
        X_clean = np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)
        X_scaled = self.scaler.transform(X_clean)
        
        # Clip scaled values to prevent overflow
        X_scaled = np.clip(X_scaled, -10, 10)
        
        X_t = torch.FloatTensor(X_scaled).to(device)
        
        self.model.eval()
        with torch.no_grad():
            proba = self.model(X_t).cpu().numpy()
        
        # Clip probabilities to valid range (numerical stability)
        proba = clip_probabilities(proba)
        
        # Handle any remaining NaN values
        proba = np.nan_to_num(proba, nan=0.5)
        
        # Return probabilities for both classes
        return np.column_stack([1 - proba, proba])
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)
    
    def get_feature_importance(
        self,
        feature_names: List[str] = None
    ) -> pd.DataFrame:
        """
        Get feature importance from attention weights.
        
        Args:
            feature_names: Optional list of feature names
        
        Returns:
            DataFrame with feature importances
        """
        if self.feature_importances_ is None:
            return pd.DataFrame()
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(self.feature_importances_))]
        
        importance = self.feature_importances_
        if len(importance) != len(feature_names):
            # Handle CLS token if present
            importance = importance[-len(feature_names):]
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return df
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        from sklearn.metrics import (
            roc_auc_score, accuracy_score, f1_score, 
            precision_score, recall_score, brier_score_loss
        )
        
        y_proba = self.predict_proba(X)[:, 1]
        y_pred = self.predict(X)
        
        return {
            'auc_roc': roc_auc_score(y, y_proba),
            'accuracy': accuracy_score(y, y_pred),
            'f1_score': f1_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'brier_score': brier_score_loss(y, y_proba)
        }


class EnsembleDeepLearning(BaseEstimator, ClassifierMixin):
    """
    Ensemble of deep learning models for robust predictions.
    Combines MLP, TabNet, and Transformer predictions.
    """
    
    def __init__(
        self,
        architectures: List[str] = ['mlp', 'tabnet', 'transformer'],
        n_epochs: int = 100,
        ensemble_method: str = 'average',
        random_state: int = 42
    ):
        """
        Initialize ensemble.
        
        Args:
            architectures: List of architectures to include
            n_epochs: Training epochs per model
            ensemble_method: How to combine predictions ('average', 'weighted')
            random_state: Random seed
        """
        self.architectures = architectures
        self.n_epochs = n_epochs
        self.ensemble_method = ensemble_method
        self.random_state = random_state
        
        self.models = {}
        self.weights = {}
        self.classes_ = np.array([0, 1])
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None
    ) -> 'EnsembleDeepLearning':
        """Fit all models in the ensemble."""
        logger.info(f"Training ensemble with {len(self.architectures)} models")
        
        # Create validation set for weighting
        if X_val is None:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.15, random_state=self.random_state, stratify=y
            )
        else:
            X_train, y_train = X, y
        
        val_aucs = {}
        
        for arch in self.architectures:
            logger.info(f"Training {arch}...")
            
            model = DeepLearningClassifier(
                architecture=arch,
                n_epochs=self.n_epochs,
                random_state=self.random_state,
                verbose=False
            )
            
            model.fit(X_train, y_train, X_val, y_val)
            self.models[arch] = model
            
            # Get validation AUC for weighting
            metrics = model.evaluate(X_val, y_val)
            val_aucs[arch] = metrics['auc_roc']
            logger.info(f"  {arch} validation AUC: {val_aucs[arch]:.4f}")
        
        # Calculate weights based on validation performance
        if self.ensemble_method == 'weighted':
            total_auc = sum(val_aucs.values())
            self.weights = {arch: auc / total_auc for arch, auc in val_aucs.items()}
        else:
            self.weights = {arch: 1.0 / len(self.architectures) for arch in self.architectures}
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities using ensemble."""
        if not self.models:
            raise ValueError("Models must be fitted first")
        
        # Collect predictions
        all_proba = []
        for arch, model in self.models.items():
            proba = model.predict_proba(X)[:, 1]
            all_proba.append(self.weights[arch] * proba)
        
        # Combine predictions
        ensemble_proba = np.sum(all_proba, axis=0)
        
        return np.column_stack([1 - ensemble_proba, ensemble_proba])
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Evaluate ensemble and individual models."""
        from sklearn.metrics import roc_auc_score
        
        results = {'ensemble': {}}
        
        # Ensemble performance
        y_proba = self.predict_proba(X)[:, 1]
        results['ensemble']['auc_roc'] = roc_auc_score(y, y_proba)
        
        # Individual model performance
        for arch, model in self.models.items():
            results[arch] = model.evaluate(X, y)
        
        return results


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    # Generate test data
    X, y = make_classification(
        n_samples=2000,
        n_features=30,
        n_informative=15,
        n_redundant=5,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("=== Deep Learning Models Test ===")
    
    if TORCH_AVAILABLE:
        # Test MLP
        print("\n--- MLP with Attention ---")
        mlp = DeepLearningClassifier(
            architecture='mlp',
            n_epochs=50,
            use_attention=True,
            verbose=True
        )
        mlp.fit(X_train, y_train)
        mlp_metrics = mlp.evaluate(X_test, y_test)
        print(f"MLP AUC: {mlp_metrics['auc_roc']:.4f}")
        
        # Feature importance
        importance = mlp.get_feature_importance()
        print(f"Top 5 features: {importance.head()}")
        
        # Test TabNet
        print("\n--- TabNet ---")
        tabnet = DeepLearningClassifier(
            architecture='tabnet',
            n_epochs=50,
            verbose=True
        )
        tabnet.fit(X_train, y_train)
        tabnet_metrics = tabnet.evaluate(X_test, y_test)
        print(f"TabNet AUC: {tabnet_metrics['auc_roc']:.4f}")
        
        # Test Transformer
        print("\n--- Tabular Transformer ---")
        transformer = DeepLearningClassifier(
            architecture='transformer',
            n_epochs=50,
            verbose=True
        )
        transformer.fit(X_train, y_train)
        transformer_metrics = transformer.evaluate(X_test, y_test)
        print(f"Transformer AUC: {transformer_metrics['auc_roc']:.4f}")
        
        # Test Ensemble
        print("\n--- Deep Learning Ensemble ---")
        ensemble = EnsembleDeepLearning(
            architectures=['mlp', 'tabnet', 'transformer'],
            n_epochs=30,
            ensemble_method='weighted'
        )
        ensemble.fit(X_train, y_train)
        ensemble_results = ensemble.evaluate(X_test, y_test)
        print(f"Ensemble AUC: {ensemble_results['ensemble']['auc_roc']:.4f}")
    else:
        print("PyTorch not available. Install with: pip install torch")
