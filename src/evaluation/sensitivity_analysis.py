"""
Sensitivity Analysis Module for CVD Risk Prediction.

Evaluates model robustness to:
- Missing data patterns
- Outliers and extreme values
- Feature perturbations
- Label noise
- Distribution shift
- Sample size variations
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.base import clone
from sklearn.impute import SimpleImputer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MissingDataAnalysis:
    """
    Analyze model sensitivity to missing data patterns.
    """
    
    def __init__(
        self,
        model,
        cv: int = 5,
        random_state: int = 42
    ):
        """
        Initialize missing data analysis.
        
        Args:
            model: Model to evaluate
            cv: Cross-validation folds
            random_state: Random seed
        """
        self.model = model
        self.cv = cv
        self.random_state = random_state
        np.random.seed(random_state)
    
    def _evaluate_with_missing(
        self,
        X: np.ndarray,
        y: np.ndarray,
        imputation_strategy: str = 'mean'
    ) -> Dict[str, float]:
        """Evaluate model with imputed missing values."""
        # Impute missing values
        imputer = SimpleImputer(strategy=imputation_strategy)
        X_imputed = imputer.fit_transform(X)
        
        cv = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        aucs = []
        
        for train_idx, val_idx in cv.split(X_imputed, y):
            model = clone(self.model)
            model.fit(X_imputed[train_idx], y[train_idx])
            y_prob = model.predict_proba(X_imputed[val_idx])[:, 1]
            aucs.append(roc_auc_score(y[val_idx], y_prob))
        
        return {
            'auc_mean': np.mean(aucs),
            'auc_std': np.std(aucs)
        }
    
    def analyze_missing_completely_at_random(
        self,
        X: np.ndarray,
        y: np.ndarray,
        missing_rates: List[float] = None
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to Missing Completely At Random (MCAR).
        
        Args:
            X: Features
            y: Targets
            missing_rates: List of missing rates to test
            
        Returns:
            DataFrame with results
        """
        if missing_rates is None:
            missing_rates = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
        
        results = []
        
        for rate in missing_rates:
            logger.info(f"Testing MCAR with {rate*100:.0f}% missing")
            
            # Create missing data
            X_missing = X.copy()
            mask = np.random.random(X.shape) < rate
            X_missing[mask] = np.nan
            
            # Evaluate
            metrics = self._evaluate_with_missing(X_missing, y)
            metrics['missing_rate'] = rate
            metrics['missing_type'] = 'MCAR'
            metrics['n_missing'] = mask.sum()
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def analyze_missing_at_random(
        self,
        X: np.ndarray,
        y: np.ndarray,
        missing_rates: List[float] = None,
        dependent_feature_idx: int = 0
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to Missing At Random (MAR).
        
        Missingness depends on observed values.
        
        Args:
            X: Features
            y: Targets
            missing_rates: List of missing rates
            dependent_feature_idx: Feature that determines missingness
            
        Returns:
            DataFrame with results
        """
        if missing_rates is None:
            missing_rates = [0.0, 0.05, 0.10, 0.15, 0.20]
        
        results = []
        
        for rate in missing_rates:
            logger.info(f"Testing MAR with {rate*100:.0f}% missing")
            
            X_missing = X.copy()
            
            # Missingness probability depends on another feature
            dependent_values = X[:, dependent_feature_idx]
            # Higher values -> higher probability of missing in other features
            missing_prob = (dependent_values - dependent_values.min()) / (dependent_values.max() - dependent_values.min() + 1e-10)
            missing_prob = missing_prob * rate * 2  # Scale to achieve target rate
            
            for i in range(X.shape[1]):
                if i != dependent_feature_idx:
                    mask = np.random.random(len(X)) < missing_prob
                    X_missing[mask, i] = np.nan
            
            metrics = self._evaluate_with_missing(X_missing, y)
            metrics['missing_rate'] = rate
            metrics['missing_type'] = 'MAR'
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def analyze_missing_not_at_random(
        self,
        X: np.ndarray,
        y: np.ndarray,
        missing_rates: List[float] = None
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to Missing Not At Random (MNAR).
        
        Missingness depends on the missing value itself.
        
        Args:
            X: Features
            y: Targets
            missing_rates: List of missing rates
            
        Returns:
            DataFrame with results
        """
        if missing_rates is None:
            missing_rates = [0.0, 0.05, 0.10, 0.15, 0.20]
        
        results = []
        
        for rate in missing_rates:
            logger.info(f"Testing MNAR with {rate*100:.0f}% missing")
            
            X_missing = X.copy()
            
            # Extreme values more likely to be missing
            for i in range(X.shape[1]):
                col = X[:, i]
                # High values more likely to be missing
                percentile = (col - col.min()) / (col.max() - col.min() + 1e-10)
                missing_prob = percentile * rate * 2
                mask = np.random.random(len(X)) < missing_prob
                X_missing[mask, i] = np.nan
            
            metrics = self._evaluate_with_missing(X_missing, y)
            metrics['missing_rate'] = rate
            metrics['missing_type'] = 'MNAR'
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def compare_imputation_strategies(
        self,
        X: np.ndarray,
        y: np.ndarray,
        missing_rate: float = 0.15
    ) -> pd.DataFrame:
        """
        Compare different imputation strategies.
        
        Args:
            X: Features
            y: Targets
            missing_rate: Rate of missing data
            
        Returns:
            DataFrame comparing strategies
        """
        # Create missing data
        X_missing = X.copy()
        mask = np.random.random(X.shape) < missing_rate
        X_missing[mask] = np.nan
        
        strategies = ['mean', 'median', 'most_frequent']
        results = []
        
        for strategy in strategies:
            metrics = self._evaluate_with_missing(X_missing, y, strategy)
            metrics['strategy'] = strategy
            results.append(metrics)
        
        return pd.DataFrame(results)


class OutlierSensitivity:
    """
    Analyze model sensitivity to outliers.
    """
    
    def __init__(
        self,
        model,
        cv: int = 5,
        random_state: int = 42
    ):
        self.model = model
        self.cv = cv
        self.random_state = random_state
        np.random.seed(random_state)
    
    def _evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        cv = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        aucs = []
        
        for train_idx, val_idx in cv.split(X, y):
            model = clone(self.model)
            model.fit(X[train_idx], y[train_idx])
            y_prob = model.predict_proba(X[val_idx])[:, 1]
            aucs.append(roc_auc_score(y[val_idx], y_prob))
        
        return {'auc_mean': np.mean(aucs), 'auc_std': np.std(aucs)}
    
    def analyze_outlier_injection(
        self,
        X: np.ndarray,
        y: np.ndarray,
        outlier_rates: List[float] = None,
        outlier_magnitude: float = 5.0
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to injected outliers.
        
        Args:
            X: Features
            y: Targets
            outlier_rates: Rates of outlier injection
            outlier_magnitude: Standard deviations for outliers
            
        Returns:
            DataFrame with results
        """
        if outlier_rates is None:
            outlier_rates = [0.0, 0.01, 0.02, 0.05, 0.10]
        
        results = []
        
        # Baseline
        baseline = self._evaluate(X, y)
        baseline['outlier_rate'] = 0.0
        baseline['type'] = 'baseline'
        results.append(baseline)
        
        for rate in outlier_rates[1:]:
            logger.info(f"Testing with {rate*100:.0f}% outliers")
            
            X_outlier = X.copy()
            n_outliers = int(len(X) * rate)
            
            # Randomly select samples and features
            outlier_samples = np.random.choice(len(X), n_outliers, replace=False)
            outlier_features = np.random.randint(0, X.shape[1], n_outliers)
            
            # Inject outliers
            for i, (sample, feature) in enumerate(zip(outlier_samples, outlier_features)):
                std = X[:, feature].std()
                direction = np.random.choice([-1, 1])
                X_outlier[sample, feature] += direction * outlier_magnitude * std
            
            metrics = self._evaluate(X_outlier, y)
            metrics['outlier_rate'] = rate
            metrics['type'] = 'injected'
            metrics['auc_drop'] = baseline['auc_mean'] - metrics['auc_mean']
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def analyze_outlier_removal(
        self,
        X: np.ndarray,
        y: np.ndarray,
        methods: List[str] = None
    ) -> pd.DataFrame:
        """
        Analyze effect of different outlier removal methods.
        
        Args:
            X: Features
            y: Targets
            methods: Outlier detection methods
            
        Returns:
            DataFrame with results
        """
        if methods is None:
            methods = ['none', 'iqr', 'zscore']
        
        results = []
        
        for method in methods:
            logger.info(f"Testing outlier removal: {method}")
            
            if method == 'none':
                X_clean, y_clean = X, y
            elif method == 'iqr':
                X_clean, y_clean = self._remove_iqr_outliers(X, y)
            elif method == 'zscore':
                X_clean, y_clean = self._remove_zscore_outliers(X, y)
            else:
                continue
            
            metrics = self._evaluate(X_clean, y_clean)
            metrics['method'] = method
            metrics['n_samples'] = len(X_clean)
            metrics['pct_removed'] = (len(X) - len(X_clean)) / len(X) * 100
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def _remove_iqr_outliers(
        self,
        X: np.ndarray,
        y: np.ndarray,
        factor: float = 1.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Remove outliers using IQR method."""
        mask = np.ones(len(X), dtype=bool)
        
        for i in range(X.shape[1]):
            q1, q3 = np.percentile(X[:, i], [25, 75])
            iqr = q3 - q1
            lower = q1 - factor * iqr
            upper = q3 + factor * iqr
            mask &= (X[:, i] >= lower) & (X[:, i] <= upper)
        
        return X[mask], y[mask]
    
    def _remove_zscore_outliers(
        self,
        X: np.ndarray,
        y: np.ndarray,
        threshold: float = 3.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Remove outliers using z-score method."""
        z_scores = np.abs((X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10))
        mask = (z_scores < threshold).all(axis=1)
        return X[mask], y[mask]


class FeaturePerturbation:
    """
    Analyze model sensitivity to feature perturbations.
    """
    
    def __init__(
        self,
        model,
        feature_names: List[str] = None,
        cv: int = 5,
        random_state: int = 42
    ):
        self.model = model
        self.feature_names = feature_names
        self.cv = cv
        self.random_state = random_state
        np.random.seed(random_state)
    
    def analyze_noise_sensitivity(
        self,
        X: np.ndarray,
        y: np.ndarray,
        noise_levels: List[float] = None
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to Gaussian noise in features.
        
        Args:
            X: Features
            y: Targets
            noise_levels: Standard deviations of noise (as fraction of feature std)
            
        Returns:
            DataFrame with results
        """
        if noise_levels is None:
            noise_levels = [0.0, 0.01, 0.05, 0.10, 0.20, 0.30]
        
        results = []
        feature_stds = X.std(axis=0)
        
        for noise_level in noise_levels:
            logger.info(f"Testing noise level: {noise_level}")
            
            X_noisy = X + np.random.normal(0, noise_level, X.shape) * feature_stds
            
            cv = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
            aucs = []
            
            for train_idx, val_idx in cv.split(X_noisy, y):
                model = clone(self.model)
                model.fit(X_noisy[train_idx], y[train_idx])
                y_prob = model.predict_proba(X_noisy[val_idx])[:, 1]
                aucs.append(roc_auc_score(y[val_idx], y_prob))
            
            results.append({
                'noise_level': noise_level,
                'auc_mean': np.mean(aucs),
                'auc_std': np.std(aucs)
            })
        
        df = pd.DataFrame(results)
        df['auc_drop'] = df['auc_mean'].iloc[0] - df['auc_mean']
        return df
    
    def analyze_feature_permutation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_permutations: int = 10
    ) -> pd.DataFrame:
        """
        Analyze feature importance via permutation.
        
        Args:
            X: Features
            y: Targets
            n_permutations: Number of permutations per feature
            
        Returns:
            DataFrame with permutation importance
        """
        # Train model
        model = clone(self.model)
        model.fit(X, y)
        
        # Baseline score
        y_prob = model.predict_proba(X)[:, 1]
        baseline_auc = roc_auc_score(y, y_prob)
        
        results = []
        
        for i in range(X.shape[1]):
            feature_name = self.feature_names[i] if self.feature_names else f'feature_{i}'
            logger.info(f"Permuting feature: {feature_name}")
            
            auc_drops = []
            
            for _ in range(n_permutations):
                X_permuted = X.copy()
                X_permuted[:, i] = np.random.permutation(X_permuted[:, i])
                
                y_prob = model.predict_proba(X_permuted)[:, 1]
                auc = roc_auc_score(y, y_prob)
                auc_drops.append(baseline_auc - auc)
            
            results.append({
                'feature': feature_name,
                'importance_mean': np.mean(auc_drops),
                'importance_std': np.std(auc_drops)
            })
        
        return pd.DataFrame(results).sort_values('importance_mean', ascending=False)


class LabelNoiseSensitivity:
    """
    Analyze model sensitivity to label noise.
    """
    
    def __init__(
        self,
        model,
        cv: int = 5,
        random_state: int = 42
    ):
        self.model = model
        self.cv = cv
        self.random_state = random_state
        np.random.seed(random_state)
    
    def analyze_label_noise(
        self,
        X: np.ndarray,
        y: np.ndarray,
        noise_rates: List[float] = None
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to label noise (flipped labels).
        
        Args:
            X: Features
            y: Targets
            noise_rates: Rates of label flipping
            
        Returns:
            DataFrame with results
        """
        if noise_rates is None:
            noise_rates = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15]
        
        results = []
        
        for rate in noise_rates:
            logger.info(f"Testing label noise rate: {rate*100:.0f}%")
            
            y_noisy = y.copy()
            n_flip = int(len(y) * rate)
            flip_idx = np.random.choice(len(y), n_flip, replace=False)
            y_noisy[flip_idx] = 1 - y_noisy[flip_idx]
            
            cv = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
            aucs = []
            
            for train_idx, val_idx in cv.split(X, y_noisy):
                model = clone(self.model)
                model.fit(X[train_idx], y_noisy[train_idx])
                # Evaluate on clean labels
                y_prob = model.predict_proba(X[val_idx])[:, 1]
                aucs.append(roc_auc_score(y[val_idx], y_prob))
            
            results.append({
                'noise_rate': rate,
                'auc_mean': np.mean(aucs),
                'auc_std': np.std(aucs)
            })
        
        df = pd.DataFrame(results)
        df['auc_drop'] = df['auc_mean'].iloc[0] - df['auc_mean']
        return df


class SampleSizeSensitivity:
    """
    Analyze model sensitivity to sample size (learning curves).
    """
    
    def __init__(
        self,
        model,
        cv: int = 5,
        random_state: int = 42
    ):
        self.model = model
        self.cv = cv
        self.random_state = random_state
        np.random.seed(random_state)
    
    def analyze_learning_curve(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_sizes: List[float] = None
    ) -> pd.DataFrame:
        """
        Generate learning curve data.
        
        Args:
            X: Features
            y: Targets
            train_sizes: Fractions of training data to use
            
        Returns:
            DataFrame with learning curve data
        """
        if train_sizes is None:
            train_sizes = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
        
        results = []
        
        for size in train_sizes:
            n_samples = int(len(X) * size)
            logger.info(f"Testing with {n_samples} samples ({size*100:.0f}%)")
            
            # Subsample
            idx = np.random.choice(len(X), n_samples, replace=False)
            X_sub, y_sub = X[idx], y[idx]
            
            cv = StratifiedKFold(n_splits=min(self.cv, n_samples // 10), 
                                shuffle=True, random_state=self.random_state)
            
            train_aucs = []
            val_aucs = []
            
            for train_idx, val_idx in cv.split(X_sub, y_sub):
                model = clone(self.model)
                model.fit(X_sub[train_idx], y_sub[train_idx])
                
                # Training score
                y_prob_train = model.predict_proba(X_sub[train_idx])[:, 1]
                train_aucs.append(roc_auc_score(y_sub[train_idx], y_prob_train))
                
                # Validation score
                y_prob_val = model.predict_proba(X_sub[val_idx])[:, 1]
                val_aucs.append(roc_auc_score(y_sub[val_idx], y_prob_val))
            
            results.append({
                'train_size': size,
                'n_samples': n_samples,
                'train_auc_mean': np.mean(train_aucs),
                'train_auc_std': np.std(train_aucs),
                'val_auc_mean': np.mean(val_aucs),
                'val_auc_std': np.std(val_aucs),
                'gap': np.mean(train_aucs) - np.mean(val_aucs)
            })
        
        return pd.DataFrame(results)


class SensitivityAnalyzer:
    """
    Comprehensive sensitivity analysis framework.
    """
    
    def __init__(
        self,
        model,
        feature_names: List[str] = None,
        cv: int = 5,
        random_state: int = 42
    ):
        """
        Initialize sensitivity analyzer.
        
        Args:
            model: Model to analyze
            feature_names: Feature names
            cv: Cross-validation folds
            random_state: Random seed
        """
        self.model = model
        self.feature_names = feature_names
        self.cv = cv
        self.random_state = random_state
        
        self.missing_analyzer = MissingDataAnalysis(model, cv, random_state)
        self.outlier_analyzer = OutlierSensitivity(model, cv, random_state)
        self.perturbation_analyzer = FeaturePerturbation(model, feature_names, cv, random_state)
        self.label_analyzer = LabelNoiseSensitivity(model, cv, random_state)
        self.sample_analyzer = SampleSizeSensitivity(model, cv, random_state)
    
    def run_full_analysis(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, pd.DataFrame]:
        """
        Run comprehensive sensitivity analysis.
        
        Args:
            X: Features
            y: Targets
            
        Returns:
            Dictionary with all analysis results
        """
        logger.info("Running comprehensive sensitivity analysis...")
        
        results = {}
        
        # Missing data
        logger.info("Analyzing missing data sensitivity...")
        results['missing_mcar'] = self.missing_analyzer.analyze_missing_completely_at_random(X, y)
        results['imputation_comparison'] = self.missing_analyzer.compare_imputation_strategies(X, y)
        
        # Outliers
        logger.info("Analyzing outlier sensitivity...")
        results['outlier_injection'] = self.outlier_analyzer.analyze_outlier_injection(X, y)
        results['outlier_removal'] = self.outlier_analyzer.analyze_outlier_removal(X, y)
        
        # Feature perturbation
        logger.info("Analyzing feature perturbation sensitivity...")
        results['noise_sensitivity'] = self.perturbation_analyzer.analyze_noise_sensitivity(X, y)
        
        # Label noise
        logger.info("Analyzing label noise sensitivity...")
        results['label_noise'] = self.label_analyzer.analyze_label_noise(X, y)
        
        # Sample size
        logger.info("Analyzing sample size sensitivity...")
        results['learning_curve'] = self.sample_analyzer.analyze_learning_curve(X, y)
        
        return results
    
    def get_robustness_summary(
        self,
        results: Dict[str, pd.DataFrame]
    ) -> Dict[str, Any]:
        """
        Summarize robustness from sensitivity analysis.
        
        Args:
            results: Results from run_full_analysis
            
        Returns:
            Dictionary with robustness summary
        """
        summary = {}
        
        # Missing data robustness
        if 'missing_mcar' in results:
            mcar = results['missing_mcar']
            baseline_auc = mcar[mcar['missing_rate'] == 0]['auc_mean'].values[0]
            auc_at_20pct = mcar[mcar['missing_rate'] == 0.20]['auc_mean'].values
            if len(auc_at_20pct) > 0:
                summary['missing_data_robustness'] = auc_at_20pct[0] / baseline_auc
        
        # Outlier robustness
        if 'outlier_injection' in results:
            outlier = results['outlier_injection']
            baseline_auc = outlier[outlier['outlier_rate'] == 0]['auc_mean'].values[0]
            auc_at_5pct = outlier[outlier['outlier_rate'] == 0.05]['auc_mean'].values
            if len(auc_at_5pct) > 0:
                summary['outlier_robustness'] = auc_at_5pct[0] / baseline_auc
        
        # Noise robustness
        if 'noise_sensitivity' in results:
            noise = results['noise_sensitivity']
            baseline_auc = noise[noise['noise_level'] == 0]['auc_mean'].values[0]
            auc_at_10pct = noise[noise['noise_level'] == 0.10]['auc_mean'].values
            if len(auc_at_10pct) > 0:
                summary['noise_robustness'] = auc_at_10pct[0] / baseline_auc
        
        # Label noise robustness
        if 'label_noise' in results:
            label = results['label_noise']
            baseline_auc = label[label['noise_rate'] == 0]['auc_mean'].values[0]
            auc_at_5pct = label[label['noise_rate'] == 0.05]['auc_mean'].values
            if len(auc_at_5pct) > 0:
                summary['label_noise_robustness'] = auc_at_5pct[0] / baseline_auc
        
        # Overall robustness score (average of all)
        robustness_scores = [v for k, v in summary.items() if 'robustness' in k]
        if robustness_scores:
            summary['overall_robustness'] = np.mean(robustness_scores)
        
        return summary


def run_sensitivity_analysis(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str] = None,
    output_path: str = None
) -> Dict[str, Any]:
    """
    Convenience function to run sensitivity analysis.
    
    Args:
        model: Model to analyze
        X: Features
        y: Targets
        feature_names: Feature names
        output_path: Path to save results
        
    Returns:
        Dictionary with analysis results and summary
    """
    analyzer = SensitivityAnalyzer(model, feature_names)
    results = analyzer.run_full_analysis(X, y)
    summary = analyzer.get_robustness_summary(results)
    
    if output_path:
        for name, df in results.items():
            df.to_csv(f"{output_path}_{name}.csv", index=False)
        logger.info(f"Results saved to {output_path}")
    
    return {
        'results': results,
        'summary': summary
    }
