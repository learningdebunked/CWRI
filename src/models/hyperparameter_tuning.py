"""
Hyperparameter Tuning Module for CVD Risk Prediction.

Provides automated hyperparameter optimization using:
- Optuna for Bayesian optimization
- Grid search and random search fallbacks
- Cross-validation integration
- Early stopping and pruning
- Multi-objective optimization support
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, make_scorer
from sklearn.base import clone
import logging
import warnings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check for Optuna
try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    logger.warning("Optuna not installed. Install with: pip install optuna")


class HyperparameterSpace:
    """Define hyperparameter search spaces for different model types."""
    
    @staticmethod
    def get_xgboost_space() -> Dict[str, Any]:
        """XGBoost hyperparameter space."""
        return {
            'n_estimators': {'type': 'int', 'low': 50, 'high': 500},
            'max_depth': {'type': 'int', 'low': 3, 'high': 10},
            'learning_rate': {'type': 'float', 'low': 0.01, 'high': 0.3, 'log': True},
            'subsample': {'type': 'float', 'low': 0.6, 'high': 1.0},
            'colsample_bytree': {'type': 'float', 'low': 0.6, 'high': 1.0},
            'min_child_weight': {'type': 'int', 'low': 1, 'high': 10},
            'gamma': {'type': 'float', 'low': 0, 'high': 5},
            'reg_alpha': {'type': 'float', 'low': 1e-8, 'high': 10, 'log': True},
            'reg_lambda': {'type': 'float', 'low': 1e-8, 'high': 10, 'log': True}
        }
    
    @staticmethod
    def get_lightgbm_space() -> Dict[str, Any]:
        """LightGBM hyperparameter space."""
        return {
            'n_estimators': {'type': 'int', 'low': 50, 'high': 500},
            'max_depth': {'type': 'int', 'low': 3, 'high': 12},
            'learning_rate': {'type': 'float', 'low': 0.01, 'high': 0.3, 'log': True},
            'num_leaves': {'type': 'int', 'low': 20, 'high': 150},
            'feature_fraction': {'type': 'float', 'low': 0.6, 'high': 1.0},
            'bagging_fraction': {'type': 'float', 'low': 0.6, 'high': 1.0},
            'bagging_freq': {'type': 'int', 'low': 1, 'high': 7},
            'min_child_samples': {'type': 'int', 'low': 5, 'high': 100},
            'reg_alpha': {'type': 'float', 'low': 1e-8, 'high': 10, 'log': True},
            'reg_lambda': {'type': 'float', 'low': 1e-8, 'high': 10, 'log': True}
        }
    
    @staticmethod
    def get_random_forest_space() -> Dict[str, Any]:
        """Random Forest hyperparameter space."""
        return {
            'n_estimators': {'type': 'int', 'low': 50, 'high': 500},
            'max_depth': {'type': 'int', 'low': 3, 'high': 20},
            'min_samples_split': {'type': 'int', 'low': 2, 'high': 20},
            'min_samples_leaf': {'type': 'int', 'low': 1, 'high': 10},
            'max_features': {'type': 'categorical', 'choices': ['sqrt', 'log2', None]},
            'bootstrap': {'type': 'categorical', 'choices': [True, False]}
        }
    
    @staticmethod
    def get_mlp_space() -> Dict[str, Any]:
        """MLP hyperparameter space."""
        return {
            'hidden_layer_1': {'type': 'int', 'low': 32, 'high': 256},
            'hidden_layer_2': {'type': 'int', 'low': 16, 'high': 128},
            'hidden_layer_3': {'type': 'int', 'low': 0, 'high': 64},
            'learning_rate': {'type': 'float', 'low': 1e-4, 'high': 1e-2, 'log': True},
            'dropout': {'type': 'float', 'low': 0.1, 'high': 0.5},
            'batch_size': {'type': 'categorical', 'choices': [32, 64, 128, 256]},
            'weight_decay': {'type': 'float', 'low': 1e-6, 'high': 1e-2, 'log': True}
        }
    
    @staticmethod
    def get_logistic_regression_space() -> Dict[str, Any]:
        """Logistic Regression hyperparameter space."""
        return {
            'C': {'type': 'float', 'low': 1e-4, 'high': 100, 'log': True},
            'penalty': {'type': 'categorical', 'choices': ['l1', 'l2', 'elasticnet']},
            'solver': {'type': 'categorical', 'choices': ['lbfgs', 'saga']},
            'max_iter': {'type': 'int', 'low': 100, 'high': 1000}
        }


class OptunaOptimizer:
    """
    Optuna-based hyperparameter optimization.
    """
    
    def __init__(
        self,
        model_class: Any,
        param_space: Dict[str, Any],
        metric: str = 'roc_auc',
        direction: str = 'maximize',
        n_trials: int = 100,
        cv: int = 5,
        random_state: int = 42,
        n_jobs: int = -1,
        timeout: int = None
    ):
        """
        Initialize Optuna optimizer.
        
        Args:
            model_class: Model class to optimize
            param_space: Hyperparameter search space
            metric: Optimization metric
            direction: 'maximize' or 'minimize'
            n_trials: Number of optimization trials
            cv: Cross-validation folds
            random_state: Random seed
            n_jobs: Parallel jobs
            timeout: Timeout in seconds
        """
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna required. Install with: pip install optuna")
        
        self.model_class = model_class
        self.param_space = param_space
        self.metric = metric
        self.direction = direction
        self.n_trials = n_trials
        self.cv = cv
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.timeout = timeout
        
        self.study = None
        self.best_params = None
        self.best_score = None
        self.optimization_history = []
    
    def _sample_params(self, trial: 'optuna.Trial') -> Dict[str, Any]:
        """Sample hyperparameters from search space."""
        params = {}
        
        for name, config in self.param_space.items():
            param_type = config['type']
            
            if param_type == 'int':
                params[name] = trial.suggest_int(
                    name, config['low'], config['high']
                )
            elif param_type == 'float':
                if config.get('log', False):
                    params[name] = trial.suggest_float(
                        name, config['low'], config['high'], log=True
                    )
                else:
                    params[name] = trial.suggest_float(
                        name, config['low'], config['high']
                    )
            elif param_type == 'categorical':
                params[name] = trial.suggest_categorical(
                    name, config['choices']
                )
        
        return params
    
    def _objective(self, trial: 'optuna.Trial', X: np.ndarray, y: np.ndarray) -> float:
        """Objective function for optimization."""
        params = self._sample_params(trial)
        
        try:
            model = self.model_class(**params, random_state=self.random_state)
        except TypeError:
            # Model doesn't accept random_state
            model = self.model_class(**params)
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        
        scores = []
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model_clone = clone(model)
                model_clone.fit(X_train, y_train)
            
            if hasattr(model_clone, 'predict_proba'):
                y_prob = model_clone.predict_proba(X_val)[:, 1]
            else:
                y_prob = model_clone.predict(X_val)
            
            if self.metric == 'roc_auc':
                score = roc_auc_score(y_val, y_prob)
            else:
                scorer = make_scorer(self.metric)
                score = scorer(model_clone, X_val, y_val)
            
            scores.append(score)
            
            # Report intermediate value for pruning
            trial.report(np.mean(scores), fold)
            
            if trial.should_prune():
                raise optuna.TrialPruned()
        
        return np.mean(scores)
    
    def optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Run hyperparameter optimization.
        
        Args:
            X: Features
            y: Targets
            verbose: Print progress
            
        Returns:
            Dictionary with best parameters and results
        """
        # Create study
        sampler = TPESampler(seed=self.random_state)
        pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=2)
        
        self.study = optuna.create_study(
            direction=self.direction,
            sampler=sampler,
            pruner=pruner
        )
        
        # Optimize
        optuna.logging.set_verbosity(
            optuna.logging.INFO if verbose else optuna.logging.WARNING
        )
        
        self.study.optimize(
            lambda trial: self._objective(trial, X, y),
            n_trials=self.n_trials,
            timeout=self.timeout,
            n_jobs=1,  # Optuna handles parallelism internally
            show_progress_bar=verbose
        )
        
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value
        
        # Store history
        self.optimization_history = [
            {
                'trial': t.number,
                'value': t.value,
                'params': t.params,
                'state': str(t.state)
            }
            for t in self.study.trials
        ]
        
        logger.info(f"Best score: {self.best_score:.4f}")
        logger.info(f"Best params: {self.best_params}")
        
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'n_trials': len(self.study.trials),
            'history': self.optimization_history
        }
    
    def get_best_model(self) -> Any:
        """Get model with best hyperparameters."""
        if self.best_params is None:
            raise ValueError("Must run optimize() first")
        
        try:
            return self.model_class(**self.best_params, random_state=self.random_state)
        except TypeError:
            return self.model_class(**self.best_params)
    
    def get_importance(self) -> pd.DataFrame:
        """Get hyperparameter importance."""
        if self.study is None:
            raise ValueError("Must run optimize() first")
        
        importance = optuna.importance.get_param_importances(self.study)
        
        return pd.DataFrame([
            {'parameter': k, 'importance': v}
            for k, v in importance.items()
        ]).sort_values('importance', ascending=False)
    
    def plot_optimization_history(self):
        """Plot optimization history."""
        if self.study is None:
            return None
        
        try:
            import matplotlib.pyplot as plt
            fig = optuna.visualization.matplotlib.plot_optimization_history(self.study)
            return fig
        except:
            return optuna.visualization.plot_optimization_history(self.study)
    
    def plot_param_importances(self):
        """Plot parameter importances."""
        if self.study is None:
            return None
        
        try:
            import matplotlib.pyplot as plt
            fig = optuna.visualization.matplotlib.plot_param_importances(self.study)
            return fig
        except:
            return optuna.visualization.plot_param_importances(self.study)


class GridSearchOptimizer:
    """
    Grid search optimizer (fallback when Optuna not available).
    """
    
    def __init__(
        self,
        model_class: Any,
        param_grid: Dict[str, List[Any]],
        metric: str = 'roc_auc',
        cv: int = 5,
        random_state: int = 42,
        n_jobs: int = -1
    ):
        self.model_class = model_class
        self.param_grid = param_grid
        self.metric = metric
        self.cv = cv
        self.random_state = random_state
        self.n_jobs = n_jobs
        
        self.best_params = None
        self.best_score = None
        self.cv_results = None
    
    def optimize(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Run grid search optimization."""
        from sklearn.model_selection import GridSearchCV
        
        try:
            model = self.model_class(random_state=self.random_state)
        except TypeError:
            model = self.model_class()
        
        grid_search = GridSearchCV(
            model,
            self.param_grid,
            scoring=self.metric,
            cv=self.cv,
            n_jobs=self.n_jobs,
            verbose=1
        )
        
        grid_search.fit(X, y)
        
        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_
        self.cv_results = pd.DataFrame(grid_search.cv_results_)
        
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'cv_results': self.cv_results
        }
    
    def get_best_model(self) -> Any:
        """Get model with best parameters."""
        try:
            return self.model_class(**self.best_params, random_state=self.random_state)
        except TypeError:
            return self.model_class(**self.best_params)


class HyperparameterTuner:
    """
    Unified hyperparameter tuning interface.
    """
    
    def __init__(
        self,
        model_type: str = 'xgboost',
        method: str = 'optuna',
        n_trials: int = 100,
        cv: int = 5,
        metric: str = 'roc_auc',
        random_state: int = 42
    ):
        """
        Initialize hyperparameter tuner.
        
        Args:
            model_type: Type of model ('xgboost', 'lightgbm', 'rf', 'mlp', 'lr')
            method: Optimization method ('optuna', 'grid', 'random')
            n_trials: Number of trials for Optuna
            cv: Cross-validation folds
            metric: Optimization metric
            random_state: Random seed
        """
        self.model_type = model_type
        self.method = method
        self.n_trials = n_trials
        self.cv = cv
        self.metric = metric
        self.random_state = random_state
        
        self.optimizer = None
        self.results = None
    
    def _get_model_class(self) -> Any:
        """Get model class based on type."""
        if self.model_type == 'xgboost':
            from xgboost import XGBClassifier
            return XGBClassifier
        elif self.model_type == 'lightgbm':
            from lightgbm import LGBMClassifier
            return LGBMClassifier
        elif self.model_type == 'rf':
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier
        elif self.model_type == 'lr':
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def _get_param_space(self) -> Dict[str, Any]:
        """Get parameter space based on model type."""
        if self.model_type == 'xgboost':
            return HyperparameterSpace.get_xgboost_space()
        elif self.model_type == 'lightgbm':
            return HyperparameterSpace.get_lightgbm_space()
        elif self.model_type == 'rf':
            return HyperparameterSpace.get_random_forest_space()
        elif self.model_type == 'mlp':
            return HyperparameterSpace.get_mlp_space()
        elif self.model_type == 'lr':
            return HyperparameterSpace.get_logistic_regression_space()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def tune(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_space: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Tune hyperparameters.
        
        Args:
            X: Features
            y: Targets
            param_space: Custom parameter space (optional)
            
        Returns:
            Dictionary with tuning results
        """
        model_class = self._get_model_class()
        space = param_space or self._get_param_space()
        
        if self.method == 'optuna' and OPTUNA_AVAILABLE:
            self.optimizer = OptunaOptimizer(
                model_class=model_class,
                param_space=space,
                metric=self.metric,
                n_trials=self.n_trials,
                cv=self.cv,
                random_state=self.random_state
            )
        else:
            # Convert space to grid
            param_grid = self._space_to_grid(space)
            self.optimizer = GridSearchOptimizer(
                model_class=model_class,
                param_grid=param_grid,
                metric=self.metric,
                cv=self.cv,
                random_state=self.random_state
            )
        
        self.results = self.optimizer.optimize(X, y)
        return self.results
    
    def _space_to_grid(self, space: Dict[str, Any], n_points: int = 5) -> Dict[str, List[Any]]:
        """Convert continuous space to discrete grid."""
        grid = {}
        
        for name, config in space.items():
            if config['type'] == 'int':
                grid[name] = list(np.linspace(
                    config['low'], config['high'], n_points, dtype=int
                ))
            elif config['type'] == 'float':
                if config.get('log', False):
                    grid[name] = list(np.logspace(
                        np.log10(config['low']), 
                        np.log10(config['high']), 
                        n_points
                    ))
                else:
                    grid[name] = list(np.linspace(
                        config['low'], config['high'], n_points
                    ))
            elif config['type'] == 'categorical':
                grid[name] = config['choices']
        
        return grid
    
    def get_best_model(self) -> Any:
        """Get model with best hyperparameters."""
        if self.optimizer is None:
            raise ValueError("Must run tune() first")
        return self.optimizer.get_best_model()
    
    def get_best_params(self) -> Dict[str, Any]:
        """Get best hyperparameters."""
        if self.results is None:
            raise ValueError("Must run tune() first")
        return self.results['best_params']


def tune_model(
    model_type: str,
    X: np.ndarray,
    y: np.ndarray,
    n_trials: int = 50,
    cv: int = 5
) -> Tuple[Any, Dict[str, Any]]:
    """
    Convenience function to tune a model.
    
    Args:
        model_type: Model type
        X: Features
        y: Targets
        n_trials: Number of trials
        cv: CV folds
        
    Returns:
        Tuple of (best_model, results)
    """
    tuner = HyperparameterTuner(
        model_type=model_type,
        n_trials=n_trials,
        cv=cv
    )
    
    results = tuner.tune(X, y)
    best_model = tuner.get_best_model()
    
    return best_model, results
