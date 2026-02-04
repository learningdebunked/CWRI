"""
Temporal Validation Framework for CVD Risk Prediction.

Implements time-based validation strategies critical for risk prediction models:
- Temporal train/test splits
- Rolling window validation
- Prospective validation simulation
- Temporal stability analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Generator
from datetime import datetime, timedelta
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from sklearn.base import clone
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TemporalSplitter:
    """
    Generate temporal train/test splits for time-series cross-validation.
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        gap: int = 0,
        test_size: float = 0.2,
        min_train_size: float = 0.3
    ):
        """
        Initialize temporal splitter.
        
        Args:
            n_splits: Number of temporal splits
            gap: Gap between train and test (in time units)
            test_size: Proportion of data for test set
            min_train_size: Minimum proportion of data for training
        """
        self.n_splits = n_splits
        self.gap = gap
        self.test_size = test_size
        self.min_train_size = min_train_size
    
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        time_index: np.ndarray = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate temporal train/test splits.
        
        Args:
            X: Feature array
            y: Target array (optional)
            time_index: Time index for sorting (if None, assumes data is sorted)
            
        Yields:
            Tuples of (train_indices, test_indices)
        """
        n_samples = len(X)
        
        if time_index is not None:
            # Sort by time
            sorted_idx = np.argsort(time_index)
        else:
            sorted_idx = np.arange(n_samples)
        
        # Calculate split points
        test_samples = int(n_samples * self.test_size)
        min_train = int(n_samples * self.min_train_size)
        
        # Generate expanding window splits
        for i in range(self.n_splits):
            # Calculate test start position
            test_start = min_train + i * (n_samples - min_train - test_samples) // (self.n_splits - 1) if self.n_splits > 1 else min_train
            test_start = min(test_start, n_samples - test_samples)
            
            # Apply gap
            train_end = test_start - self.gap
            test_end = test_start + test_samples
            
            if train_end < min_train:
                continue
            
            train_idx = sorted_idx[:train_end]
            test_idx = sorted_idx[test_start:test_end]
            
            yield train_idx, test_idx
    
    def get_n_splits(self) -> int:
        return self.n_splits


class RollingWindowValidator:
    """
    Rolling window cross-validation for temporal data.
    
    Simulates prospective validation by training on past data
    and testing on future data.
    """
    
    def __init__(
        self,
        window_size: int = None,
        step_size: int = None,
        min_train_samples: int = 100,
        min_test_samples: int = 50
    ):
        """
        Initialize rolling window validator.
        
        Args:
            window_size: Size of training window (None for expanding)
            step_size: Step size between windows
            min_train_samples: Minimum training samples
            min_test_samples: Minimum test samples
        """
        self.window_size = window_size
        self.step_size = step_size
        self.min_train_samples = min_train_samples
        self.min_test_samples = min_test_samples
    
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        time_index: np.ndarray = None
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate rolling window splits.
        
        Args:
            X: Feature array
            y: Target array
            time_index: Time index
            
        Yields:
            Tuples of (train_indices, test_indices)
        """
        n_samples = len(X)
        
        if time_index is not None:
            sorted_idx = np.argsort(time_index)
        else:
            sorted_idx = np.arange(n_samples)
        
        step = self.step_size or self.min_test_samples
        
        # Start from minimum training size
        train_end = self.min_train_samples
        
        while train_end + self.min_test_samples <= n_samples:
            # Training window
            if self.window_size:
                train_start = max(0, train_end - self.window_size)
            else:
                train_start = 0  # Expanding window
            
            train_idx = sorted_idx[train_start:train_end]
            
            # Test window
            test_start = train_end
            test_end = min(test_start + self.min_test_samples, n_samples)
            test_idx = sorted_idx[test_start:test_end]
            
            if len(train_idx) >= self.min_train_samples and len(test_idx) >= self.min_test_samples:
                yield train_idx, test_idx
            
            train_end += step


class TemporalValidator:
    """
    Comprehensive temporal validation framework.
    """
    
    def __init__(
        self,
        model,
        metrics: List[str] = None
    ):
        """
        Initialize temporal validator.
        
        Args:
            model: Model to validate (must have fit/predict_proba)
            metrics: List of metrics to compute
        """
        self.model = model
        self.metrics = metrics or ['auc_roc', 'auc_pr', 'brier_score']
        self.results = []
    
    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, float]:
        """Compute evaluation metrics."""
        results = {}
        
        if 'auc_roc' in self.metrics:
            try:
                results['auc_roc'] = roc_auc_score(y_true, y_prob)
            except:
                results['auc_roc'] = np.nan
        
        if 'auc_pr' in self.metrics:
            try:
                results['auc_pr'] = average_precision_score(y_true, y_prob)
            except:
                results['auc_pr'] = np.nan
        
        if 'brier_score' in self.metrics:
            results['brier_score'] = brier_score_loss(y_true, y_prob)
        
        return results
    
    def temporal_cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        time_index: np.ndarray = None,
        n_splits: int = 5
    ) -> pd.DataFrame:
        """
        Perform temporal cross-validation.
        
        Args:
            X: Features
            y: Targets
            time_index: Time index for temporal ordering
            n_splits: Number of temporal splits
            
        Returns:
            DataFrame with validation results
        """
        splitter = TemporalSplitter(n_splits=n_splits)
        results = []
        
        for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, time_index)):
            logger.info(f"Temporal fold {fold + 1}/{n_splits}: "
                       f"train={len(train_idx)}, test={len(test_idx)}")
            
            # Clone and fit model
            model = clone(self.model)
            model.fit(X[train_idx], y[train_idx])
            
            # Predict
            y_prob = model.predict_proba(X[test_idx])[:, 1]
            
            # Compute metrics
            fold_metrics = self._compute_metrics(y[test_idx], y_prob)
            fold_metrics['fold'] = fold + 1
            fold_metrics['train_size'] = len(train_idx)
            fold_metrics['test_size'] = len(test_idx)
            fold_metrics['train_prevalence'] = y[train_idx].mean()
            fold_metrics['test_prevalence'] = y[test_idx].mean()
            
            results.append(fold_metrics)
        
        self.results = results
        return pd.DataFrame(results)
    
    def rolling_window_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        time_index: np.ndarray = None,
        window_size: int = None
    ) -> pd.DataFrame:
        """
        Perform rolling window validation.
        
        Args:
            X: Features
            y: Targets
            time_index: Time index
            window_size: Training window size
            
        Returns:
            DataFrame with validation results
        """
        validator = RollingWindowValidator(window_size=window_size)
        results = []
        
        for fold, (train_idx, test_idx) in enumerate(validator.split(X, y, time_index)):
            model = clone(self.model)
            model.fit(X[train_idx], y[train_idx])
            
            y_prob = model.predict_proba(X[test_idx])[:, 1]
            
            fold_metrics = self._compute_metrics(y[test_idx], y_prob)
            fold_metrics['fold'] = fold + 1
            fold_metrics['train_size'] = len(train_idx)
            fold_metrics['test_size'] = len(test_idx)
            
            if time_index is not None:
                fold_metrics['train_end_time'] = time_index[train_idx].max()
                fold_metrics['test_start_time'] = time_index[test_idx].min()
            
            results.append(fold_metrics)
        
        return pd.DataFrame(results)
    
    def temporal_stability_analysis(
        self,
        X: np.ndarray,
        y: np.ndarray,
        time_index: np.ndarray,
        n_periods: int = 4
    ) -> pd.DataFrame:
        """
        Analyze model stability across time periods.
        
        Args:
            X: Features
            y: Targets
            time_index: Time index
            n_periods: Number of time periods
            
        Returns:
            DataFrame with stability analysis
        """
        # Sort by time
        sorted_idx = np.argsort(time_index)
        X_sorted = X[sorted_idx]
        y_sorted = y[sorted_idx]
        time_sorted = time_index[sorted_idx]
        
        # Split into periods
        period_size = len(X) // n_periods
        
        # Train on first half
        train_end = len(X) // 2
        model = clone(self.model)
        model.fit(X_sorted[:train_end], y_sorted[:train_end])
        
        results = []
        
        for period in range(n_periods):
            start = period * period_size
            end = min((period + 1) * period_size, len(X))
            
            period_X = X_sorted[start:end]
            period_y = y_sorted[start:end]
            
            if len(period_y) > 10 and period_y.sum() > 0:
                y_prob = model.predict_proba(period_X)[:, 1]
                
                metrics = self._compute_metrics(period_y, y_prob)
                metrics['period'] = period + 1
                metrics['n_samples'] = len(period_y)
                metrics['prevalence'] = period_y.mean()
                metrics['time_start'] = time_sorted[start]
                metrics['time_end'] = time_sorted[end - 1]
                
                results.append(metrics)
        
        return pd.DataFrame(results)
    
    def prospective_validation_simulation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        time_index: np.ndarray,
        train_cutoff: float = 0.7,
        update_frequency: int = None
    ) -> Dict[str, Any]:
        """
        Simulate prospective validation with optional model updates.
        
        Args:
            X: Features
            y: Targets
            time_index: Time index
            train_cutoff: Proportion of data for initial training
            update_frequency: How often to update model (None for no updates)
            
        Returns:
            Dictionary with prospective validation results
        """
        sorted_idx = np.argsort(time_index)
        X_sorted = X[sorted_idx]
        y_sorted = y[sorted_idx]
        
        train_end = int(len(X) * train_cutoff)
        
        # Initial training
        model = clone(self.model)
        model.fit(X_sorted[:train_end], y_sorted[:train_end])
        
        # Prospective predictions
        test_X = X_sorted[train_end:]
        test_y = y_sorted[train_end:]
        
        if update_frequency:
            # Predictions with periodic updates
            predictions = []
            current_train_end = train_end
            
            for i in range(0, len(test_X), update_frequency):
                batch_end = min(i + update_frequency, len(test_X))
                batch_X = test_X[i:batch_end]
                
                y_prob = model.predict_proba(batch_X)[:, 1]
                predictions.extend(y_prob)
                
                # Update model with new data
                if batch_end < len(test_X):
                    new_train_end = current_train_end + batch_end
                    model = clone(self.model)
                    model.fit(X_sorted[:new_train_end], y_sorted[:new_train_end])
            
            y_prob = np.array(predictions)
        else:
            y_prob = model.predict_proba(test_X)[:, 1]
        
        metrics = self._compute_metrics(test_y, y_prob)
        
        return {
            'train_size': train_end,
            'test_size': len(test_y),
            'metrics': metrics,
            'predictions': y_prob,
            'true_labels': test_y
        }
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of validation results."""
        if not self.results:
            return {}
        
        df = pd.DataFrame(self.results)
        
        summary = {}
        for metric in self.metrics:
            if metric in df.columns:
                summary[f'{metric}_mean'] = df[metric].mean()
                summary[f'{metric}_std'] = df[metric].std()
                summary[f'{metric}_min'] = df[metric].min()
                summary[f'{metric}_max'] = df[metric].max()
        
        return summary


def temporal_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    time_index: np.ndarray,
    test_size: float = 0.2,
    gap: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Temporal train/test split.
    
    Args:
        X: Features
        y: Targets
        time_index: Time index
        test_size: Proportion for test set
        gap: Gap between train and test
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    sorted_idx = np.argsort(time_index)
    n_test = int(len(X) * test_size)
    
    train_end = len(X) - n_test - gap
    test_start = len(X) - n_test
    
    train_idx = sorted_idx[:train_end]
    test_idx = sorted_idx[test_start:]
    
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
