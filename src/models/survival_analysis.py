"""
Survival Analysis for CVD Risk Prediction.
Implements Cox Proportional Hazards and other time-to-event models.
Aligns with the paper's longitudinal outcome modeling approach.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check for lifelines
try:
    from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter
    from lifelines.utils import concordance_index
    LIFELINES_AVAILABLE = True
except ImportError:
    LIFELINES_AVAILABLE = False
    logger.warning("lifelines not installed. Install with: pip install lifelines")


class SurvivalDataGenerator:
    """Generate synthetic survival data for CVD analysis."""
    
    def __init__(self, random_seed: int = 42):
        """Initialize generator."""
        self.random_seed = random_seed
        np.random.seed(random_seed)
    
    def generate_survival_data(
        self,
        n_samples: int = 5000,
        max_followup_years: float = 10.0,
        baseline_hazard: float = 0.02
    ) -> pd.DataFrame:
        """
        Generate synthetic survival data with CVD events.
        
        Args:
            n_samples: Number of participants
            max_followup_years: Maximum follow-up time in years
            baseline_hazard: Baseline annual hazard rate
        
        Returns:
            DataFrame with survival data
        """
        logger.info(f"Generating survival data for {n_samples} participants")
        
        # Demographics
        age = np.random.normal(52, 12, n_samples).clip(30, 80)
        sex = np.random.binomial(1, 0.48, n_samples)  # 1 = male
        
        # Clinical factors
        bmi = np.random.normal(26, 4, n_samples).clip(18, 45)
        systolic_bp = np.random.normal(125, 18, n_samples).clip(90, 200)
        total_cholesterol = np.random.normal(210, 40, n_samples).clip(120, 350)
        hdl = np.random.normal(55, 15, n_samples).clip(25, 90)
        smoking = np.random.binomial(1, 0.25, n_samples)
        diabetes = np.random.binomial(1, 0.1, n_samples)
        
        # Behavioral factors
        diet_quality = np.random.beta(5, 3, n_samples) * 100
        physical_activity = np.random.exponential(100, n_samples).clip(0, 400)
        sleep_hours = np.random.normal(7, 1.2, n_samples).clip(4, 10)
        stress_score = np.random.beta(3, 5, n_samples) * 100
        
        # Transaction-derived features
        healthy_spending_ratio = np.random.beta(4, 4, n_samples)
        unhealthy_spending = np.random.exponential(50, n_samples)
        
        # Wearable-derived features
        avg_daily_steps = np.random.normal(7000, 3000, n_samples).clip(1000, 20000)
        resting_hr = np.random.normal(72, 10, n_samples).clip(50, 100)
        hrv = np.random.normal(50, 15, n_samples).clip(15, 100)
        
        # Calculate hazard based on risk factors
        log_hazard = (
            0.05 * (age - 50) / 10 +
            0.3 * sex +
            0.4 * smoking +
            0.3 * diabetes +
            0.02 * (systolic_bp - 120) / 10 +
            0.015 * (total_cholesterol - 200) / 20 -
            0.02 * (hdl - 50) / 10 +
            0.03 * (bmi - 25) / 5 -
            0.01 * (diet_quality - 50) / 20 -
            0.015 * (physical_activity - 100) / 50 +
            0.01 * (stress_score - 50) / 20 -
            0.01 * (avg_daily_steps - 7000) / 3000 +
            0.02 * (resting_hr - 70) / 10 -
            0.01 * (hrv - 50) / 15 -
            0.02 * (healthy_spending_ratio - 0.5) / 0.2 +
            0.01 * unhealthy_spending / 50
        )
        
        # Individual hazard rates
        hazard = baseline_hazard * np.exp(log_hazard)
        
        # Generate event times using exponential distribution
        event_times = np.random.exponential(1 / hazard)
        
        # Generate censoring times (administrative censoring + loss to follow-up)
        censor_times = np.random.uniform(0.5, max_followup_years, n_samples)
        
        # Observed time is minimum of event and censoring time
        observed_time = np.minimum(event_times, censor_times)
        observed_time = np.minimum(observed_time, max_followup_years)
        
        # Event indicator (1 if event observed, 0 if censored)
        event = (event_times <= censor_times) & (event_times <= max_followup_years)
        
        df = pd.DataFrame({
            'participant_id': range(n_samples),
            'time_to_event': observed_time,
            'event': event.astype(int),
            'age': age,
            'sex': sex,
            'bmi': bmi,
            'systolic_bp': systolic_bp,
            'total_cholesterol': total_cholesterol,
            'hdl_cholesterol': hdl,
            'smoking': smoking,
            'diabetes': diabetes,
            'diet_quality': diet_quality,
            'physical_activity': physical_activity,
            'sleep_hours': sleep_hours,
            'stress_score': stress_score,
            'healthy_spending_ratio': healthy_spending_ratio,
            'unhealthy_spending': unhealthy_spending,
            'avg_daily_steps': avg_daily_steps,
            'resting_heart_rate': resting_hr,
            'hrv': hrv
        })
        
        logger.info(f"Generated data: {event.sum()} events ({event.mean():.1%}), "
                   f"median follow-up: {np.median(observed_time):.1f} years")
        
        return df


class CoxProportionalHazards:
    """
    Cox Proportional Hazards model for CVD risk prediction.
    Implements time-to-event analysis as described in the paper.
    """
    
    def __init__(self, penalizer: float = 0.1, l1_ratio: float = 0.0):
        """
        Initialize Cox PH model.
        
        Args:
            penalizer: Regularization strength
            l1_ratio: L1/L2 ratio (0 = L2, 1 = L1)
        """
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_fitted = False
        
        if not LIFELINES_AVAILABLE:
            logger.warning("lifelines not available. Using simplified implementation.")
    
    def fit(
        self,
        data: pd.DataFrame,
        duration_col: str = 'time_to_event',
        event_col: str = 'event',
        feature_cols: List[str] = None
    ) -> 'CoxProportionalHazards':
        """
        Fit Cox PH model.
        
        Args:
            data: DataFrame with survival data
            duration_col: Column name for time-to-event
            event_col: Column name for event indicator
            feature_cols: List of feature column names
        
        Returns:
            Self for chaining
        """
        if feature_cols is None:
            exclude_cols = [duration_col, event_col, 'participant_id']
            feature_cols = [c for c in data.columns if c not in exclude_cols]
        
        self.feature_names = feature_cols
        
        # Prepare data
        df = data[[duration_col, event_col] + feature_cols].copy()
        df = df.dropna()
        
        # Scale features
        df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
        
        if LIFELINES_AVAILABLE:
            self.model = CoxPHFitter(
                penalizer=self.penalizer,
                l1_ratio=self.l1_ratio
            )
            self.model.fit(
                df,
                duration_col=duration_col,
                event_col=event_col
            )
            logger.info(f"Cox PH model fitted. Concordance: {self.model.concordance_index_:.4f}")
        else:
            # Simplified implementation without lifelines
            self._fit_simple(df, duration_col, event_col, feature_cols)
        
        self.is_fitted = True
        return self
    
    def _fit_simple(
        self,
        data: pd.DataFrame,
        duration_col: str,
        event_col: str,
        feature_cols: List[str]
    ):
        """Simplified Cox PH fitting using partial likelihood."""
        from scipy.optimize import minimize
        
        X = data[feature_cols].values
        T = data[duration_col].values
        E = data[event_col].values
        
        n_features = X.shape[1]
        
        def negative_log_partial_likelihood(beta):
            """Negative log partial likelihood for Cox model."""
            risk_scores = X @ beta
            
            # Sort by time
            order = np.argsort(T)
            T_sorted = T[order]
            E_sorted = E[order]
            risk_sorted = risk_scores[order]
            
            log_lik = 0
            for i in range(len(T_sorted)):
                if E_sorted[i] == 1:
                    # Risk set at time T[i]
                    risk_set_mask = T_sorted >= T_sorted[i]
                    log_sum_exp = np.log(np.sum(np.exp(risk_sorted[risk_set_mask])))
                    log_lik += risk_sorted[i] - log_sum_exp
            
            # Add L2 regularization
            log_lik -= 0.5 * self.penalizer * np.sum(beta ** 2)
            
            return -log_lik
        
        # Optimize
        result = minimize(
            negative_log_partial_likelihood,
            x0=np.zeros(n_features),
            method='L-BFGS-B'
        )
        
        self._coefficients = result.x
        self._feature_names = feature_cols
        
        # Calculate concordance
        risk_scores = X @ self._coefficients
        self._concordance = self._calculate_concordance(T, E, risk_scores)
        
        logger.info(f"Simple Cox PH fitted. Concordance: {self._concordance:.4f}")
    
    def _calculate_concordance(
        self,
        T: np.ndarray,
        E: np.ndarray,
        risk_scores: np.ndarray
    ) -> float:
        """Calculate concordance index."""
        concordant = 0
        discordant = 0
        
        for i in range(len(T)):
            if E[i] == 0:
                continue
            for j in range(len(T)):
                if i == j:
                    continue
                if T[j] > T[i]:
                    if risk_scores[i] > risk_scores[j]:
                        concordant += 1
                    elif risk_scores[i] < risk_scores[j]:
                        discordant += 1
        
        total = concordant + discordant
        return concordant / total if total > 0 else 0.5
    
    def predict_hazard_ratio(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict hazard ratios for new data.
        
        Args:
            X: Feature DataFrame
        
        Returns:
            Array of hazard ratios
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        X_scaled = self.scaler.transform(X[self.feature_names])
        
        if LIFELINES_AVAILABLE:
            return np.exp(self.model.predict_log_partial_hazard(
                pd.DataFrame(X_scaled, columns=self.feature_names)
            ).values)
        else:
            return np.exp(X_scaled @ self._coefficients)
    
    def predict_survival_function(
        self,
        X: pd.DataFrame,
        times: np.ndarray = None
    ) -> pd.DataFrame:
        """
        Predict survival function for new data.
        
        Args:
            X: Feature DataFrame
            times: Time points for prediction
        
        Returns:
            DataFrame with survival probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if times is None:
            times = np.linspace(0, 10, 50)
        
        if LIFELINES_AVAILABLE:
            X_scaled = pd.DataFrame(
                self.scaler.transform(X[self.feature_names]),
                columns=self.feature_names
            )
            return self.model.predict_survival_function(X_scaled, times=times)
        else:
            # Simplified survival function
            hazard_ratios = self.predict_hazard_ratio(X)
            baseline_survival = np.exp(-0.02 * times)  # Approximate baseline
            
            survival = np.zeros((len(times), len(X)))
            for i, hr in enumerate(hazard_ratios):
                survival[:, i] = baseline_survival ** hr
            
            return pd.DataFrame(survival, index=times)
    
    def predict_risk_score(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict risk scores (log hazard ratios).
        
        Args:
            X: Feature DataFrame
        
        Returns:
            Array of risk scores
        """
        return np.log(self.predict_hazard_ratio(X))
    
    def get_coefficients(self) -> pd.DataFrame:
        """Get model coefficients with hazard ratios."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted")
        
        if LIFELINES_AVAILABLE:
            return self.model.summary
        else:
            return pd.DataFrame({
                'feature': self._feature_names,
                'coef': self._coefficients,
                'hazard_ratio': np.exp(self._coefficients)
            })
    
    def evaluate(
        self,
        data: pd.DataFrame,
        duration_col: str = 'time_to_event',
        event_col: str = 'event'
    ) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            data: Test data
            duration_col: Duration column name
            event_col: Event column name
        
        Returns:
            Dictionary with evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted")
        
        risk_scores = self.predict_risk_score(data)
        
        T = data[duration_col].values
        E = data[event_col].values
        
        # Concordance index
        if LIFELINES_AVAILABLE:
            c_index = concordance_index(T, -risk_scores, E)
        else:
            c_index = self._calculate_concordance(T, E, risk_scores)
        
        # Time-dependent AUC at specific times
        auc_results = self._time_dependent_auc(data, risk_scores, [1, 3, 5, 10])
        
        metrics = {
            'concordance_index': c_index,
            **auc_results
        }
        
        return metrics
    
    def _time_dependent_auc(
        self,
        data: pd.DataFrame,
        risk_scores: np.ndarray,
        times: List[float]
    ) -> Dict[str, float]:
        """Calculate time-dependent AUC at specific time points."""
        results = {}
        
        T = data['time_to_event'].values
        E = data['event'].values
        
        for t in times:
            # Cases: event before time t
            # Controls: event-free at time t
            cases = (T <= t) & (E == 1)
            controls = T > t
            
            if cases.sum() == 0 or controls.sum() == 0:
                continue
            
            # Calculate AUC
            case_scores = risk_scores[cases]
            control_scores = risk_scores[controls]
            
            auc = 0
            for cs in case_scores:
                auc += (control_scores < cs).sum() + 0.5 * (control_scores == cs).sum()
            
            auc /= (len(case_scores) * len(control_scores))
            results[f'auc_at_{t}y'] = auc
        
        return results


class KaplanMeierEstimator:
    """Kaplan-Meier survival estimator for descriptive analysis."""
    
    def __init__(self):
        """Initialize KM estimator."""
        self.survival_function = None
        self.timeline = None
    
    def fit(
        self,
        durations: np.ndarray,
        events: np.ndarray,
        label: str = "Overall"
    ) -> 'KaplanMeierEstimator':
        """
        Fit Kaplan-Meier estimator.
        
        Args:
            durations: Time-to-event or censoring
            events: Event indicator (1=event, 0=censored)
            label: Label for the curve
        
        Returns:
            Self for chaining
        """
        if LIFELINES_AVAILABLE:
            self.kmf = KaplanMeierFitter()
            self.kmf.fit(durations, events, label=label)
            self.survival_function = self.kmf.survival_function_
            self.timeline = self.kmf.timeline
        else:
            self._fit_simple(durations, events)
        
        return self
    
    def _fit_simple(self, durations: np.ndarray, events: np.ndarray):
        """Simple KM implementation."""
        # Sort by time
        order = np.argsort(durations)
        T = durations[order]
        E = events[order]
        
        unique_times = np.unique(T[E == 1])
        survival = [1.0]
        times = [0.0]
        
        n_at_risk = len(T)
        
        for t in unique_times:
            # Number of events at time t
            d = ((T == t) & (E == 1)).sum()
            # Number censored before t
            c = ((T < t) & (E == 0)).sum()
            
            n_at_risk -= c
            
            if n_at_risk > 0:
                survival.append(survival[-1] * (1 - d / n_at_risk))
                times.append(t)
            
            n_at_risk -= d
        
        self.timeline = np.array(times)
        self.survival_function = pd.DataFrame(
            {'KM_estimate': survival},
            index=self.timeline
        )
    
    def median_survival_time(self) -> float:
        """Get median survival time."""
        if LIFELINES_AVAILABLE:
            return self.kmf.median_survival_time_
        else:
            sf = self.survival_function['KM_estimate'].values
            times = self.timeline
            
            idx = np.where(sf <= 0.5)[0]
            if len(idx) > 0:
                return times[idx[0]]
            return np.inf
    
    def survival_at_time(self, t: float) -> float:
        """Get survival probability at time t."""
        sf = self.survival_function.iloc[:, 0].values
        times = self.timeline
        
        idx = np.searchsorted(times, t, side='right') - 1
        idx = max(0, min(idx, len(sf) - 1))
        
        return sf[idx]


def compare_survival_by_group(
    data: pd.DataFrame,
    group_col: str,
    duration_col: str = 'time_to_event',
    event_col: str = 'event'
) -> Dict[str, Any]:
    """
    Compare survival curves between groups.
    
    Args:
        data: Survival data
        group_col: Column defining groups
        duration_col: Duration column
        event_col: Event column
    
    Returns:
        Dictionary with comparison results
    """
    groups = data[group_col].unique()
    results = {'groups': {}}
    
    for group in groups:
        mask = data[group_col] == group
        km = KaplanMeierEstimator()
        km.fit(
            data.loc[mask, duration_col].values,
            data.loc[mask, event_col].values,
            label=str(group)
        )
        
        results['groups'][group] = {
            'n': mask.sum(),
            'events': data.loc[mask, event_col].sum(),
            'median_survival': km.median_survival_time(),
            'survival_5y': km.survival_at_time(5.0)
        }
    
    # Log-rank test (simplified)
    if len(groups) == 2:
        g1, g2 = groups
        m1 = data[group_col] == g1
        m2 = data[group_col] == g2
        
        # Observed vs expected events
        total_events = data[event_col].sum()
        expected_g1 = total_events * m1.sum() / len(data)
        observed_g1 = data.loc[m1, event_col].sum()
        
        chi2 = (observed_g1 - expected_g1) ** 2 / expected_g1
        results['log_rank_chi2'] = chi2
        
        # Approximate p-value
        from scipy import stats
        results['log_rank_p'] = 1 - stats.chi2.cdf(chi2, df=1)
    
    return results


if __name__ == "__main__":
    # Test survival analysis
    print("=== Survival Analysis Test ===")
    
    # Generate data
    generator = SurvivalDataGenerator(random_seed=42)
    data = generator.generate_survival_data(n_samples=3000)
    
    print(f"\nData shape: {data.shape}")
    print(f"Events: {data['event'].sum()} ({data['event'].mean():.1%})")
    print(f"Median follow-up: {data['time_to_event'].median():.2f} years")
    
    # Split data
    train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)
    
    # Fit Cox model
    print("\n=== Cox Proportional Hazards ===")
    cox = CoxProportionalHazards(penalizer=0.1)
    cox.fit(train_data)
    
    # Evaluate
    metrics = cox.evaluate(test_data)
    print(f"\nTest Metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    
    # Coefficients
    print("\n=== Model Coefficients ===")
    coefs = cox.get_coefficients()
    print(coefs.head(10))
    
    # Kaplan-Meier by smoking status
    print("\n=== Survival by Smoking Status ===")
    comparison = compare_survival_by_group(data, 'smoking')
    for group, stats in comparison['groups'].items():
        print(f"Smoking={group}: n={stats['n']}, events={stats['events']}, "
              f"median={stats['median_survival']:.2f}y, 5y-survival={stats['survival_5y']:.2%}")
    
    if 'log_rank_p' in comparison:
        print(f"Log-rank p-value: {comparison['log_rank_p']:.4f}")
