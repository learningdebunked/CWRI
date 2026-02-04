"""
Longitudinal Feature Engineering for CVD Risk Prediction.
Implements temporal patterns, trends, and time-series features from behavioral data.
Aligns with the paper's continuous monitoring approach.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LongitudinalFeatureExtractor:
    """
    Extract temporal features from longitudinal behavioral data.
    Captures trends, variability, and patterns over time.
    """
    
    def __init__(
        self,
        time_windows: List[int] = [7, 30, 90, 180],
        trend_windows: List[int] = [30, 90],
        seasonality: bool = True
    ):
        """
        Initialize longitudinal feature extractor.
        
        Args:
            time_windows: Windows for aggregation (days)
            trend_windows: Windows for trend calculation (days)
            seasonality: Whether to extract seasonal features
        """
        self.time_windows = time_windows
        self.trend_windows = trend_windows
        self.seasonality = seasonality
    
    def extract_temporal_features(
        self,
        data: pd.DataFrame,
        id_col: str = 'participant_id',
        date_col: str = 'date',
        value_cols: List[str] = None,
        reference_date: datetime = None
    ) -> pd.DataFrame:
        """
        Extract comprehensive temporal features from longitudinal data.
        
        Args:
            data: Longitudinal data with dates
            id_col: ID column name
            date_col: Date column name
            value_cols: Columns to extract features from
            reference_date: Reference date for calculations
        
        Returns:
            DataFrame with temporal features per participant
        """
        if value_cols is None:
            value_cols = [c for c in data.columns if c not in [id_col, date_col]]
        
        # Ensure date column is datetime
        data = data.copy()
        data[date_col] = pd.to_datetime(data[date_col])
        
        if reference_date is None:
            reference_date = data[date_col].max()
        
        features_list = []
        
        for pid in data[id_col].unique():
            participant_data = data[data[id_col] == pid].sort_values(date_col)
            
            features = {id_col: pid}
            
            for col in value_cols:
                if col not in participant_data.columns:
                    continue
                
                col_data = participant_data[[date_col, col]].dropna()
                
                if len(col_data) < 2:
                    continue
                
                # Window-based features
                for window in self.time_windows:
                    window_data = col_data[
                        col_data[date_col] >= reference_date - timedelta(days=window)
                    ]
                    
                    if len(window_data) > 0:
                        values = window_data[col].values
                        features[f'{col}_mean_{window}d'] = values.mean()
                        features[f'{col}_std_{window}d'] = values.std()
                        features[f'{col}_min_{window}d'] = values.min()
                        features[f'{col}_max_{window}d'] = values.max()
                        features[f'{col}_range_{window}d'] = values.max() - values.min()
                        features[f'{col}_cv_{window}d'] = (
                            values.std() / values.mean() if values.mean() != 0 else 0
                        )
                
                # Trend features
                for window in self.trend_windows:
                    trend_features = self._calculate_trend(
                        col_data, date_col, col, window, reference_date
                    )
                    features.update({
                        f'{col}_{k}_{window}d': v 
                        for k, v in trend_features.items()
                    })
                
                # Variability features
                var_features = self._calculate_variability(col_data, col)
                features.update({f'{col}_{k}': v for k, v in var_features.items()})
                
                # Autocorrelation
                if len(col_data) >= 7:
                    features[f'{col}_autocorr_lag1'] = self._autocorrelation(
                        col_data[col].values, lag=1
                    )
                    features[f'{col}_autocorr_lag7'] = self._autocorrelation(
                        col_data[col].values, lag=7
                    )
            
            # Seasonality features
            if self.seasonality:
                season_features = self._extract_seasonality(
                    participant_data, date_col, value_cols
                )
                features.update(season_features)
            
            # Engagement features
            engagement = self._calculate_engagement(
                participant_data, date_col, reference_date
            )
            features.update(engagement)
            
            features_list.append(features)
        
        return pd.DataFrame(features_list)
    
    def _calculate_trend(
        self,
        data: pd.DataFrame,
        date_col: str,
        value_col: str,
        window: int,
        reference_date: datetime
    ) -> Dict[str, float]:
        """Calculate trend features over a time window."""
        window_data = data[
            data[date_col] >= reference_date - timedelta(days=window)
        ].copy()
        
        if len(window_data) < 3:
            return {'trend_slope': 0, 'trend_r2': 0}
        
        # Convert dates to numeric (days from start)
        window_data['days'] = (
            window_data[date_col] - window_data[date_col].min()
        ).dt.days
        
        x = window_data['days'].values
        y = window_data[value_col].values
        
        # Linear regression for trend
        if len(np.unique(x)) < 2:
            return {'trend_slope': 0, 'trend_r2': 0}
        
        slope, intercept = np.polyfit(x, y, 1)
        
        # R-squared
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Trend direction
        first_half = y[:len(y)//2].mean() if len(y) >= 2 else y.mean()
        second_half = y[len(y)//2:].mean() if len(y) >= 2 else y.mean()
        trend_direction = 1 if second_half > first_half else -1
        
        return {
            'trend_slope': slope,
            'trend_r2': max(0, r2),
            'trend_direction': trend_direction,
            'trend_change': second_half - first_half
        }
    
    def _calculate_variability(
        self,
        data: pd.DataFrame,
        value_col: str
    ) -> Dict[str, float]:
        """Calculate variability features."""
        values = data[value_col].values
        
        if len(values) < 2:
            return {
                'variability_rmssd': 0,
                'variability_iqr': 0,
                'variability_entropy': 0
            }
        
        # Root mean square of successive differences (RMSSD)
        diffs = np.diff(values)
        rmssd = np.sqrt(np.mean(diffs ** 2)) if len(diffs) > 0 else 0
        
        # Interquartile range
        iqr = np.percentile(values, 75) - np.percentile(values, 25)
        
        # Approximate entropy (simplified)
        entropy = self._approximate_entropy(values)
        
        return {
            'variability_rmssd': rmssd,
            'variability_iqr': iqr,
            'variability_entropy': entropy
        }
    
    def _approximate_entropy(self, values: np.ndarray, m: int = 2, r: float = None) -> float:
        """Calculate approximate entropy (simplified)."""
        if len(values) < m + 1:
            return 0
        
        if r is None:
            r = 0.2 * np.std(values)
        
        if r == 0:
            return 0
        
        # Simplified entropy based on histogram
        hist, _ = np.histogram(values, bins=10)
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        
        return -np.sum(hist * np.log(hist))
    
    def _autocorrelation(self, values: np.ndarray, lag: int) -> float:
        """Calculate autocorrelation at specified lag."""
        if len(values) <= lag:
            return 0
        
        mean = values.mean()
        var = values.var()
        
        if var == 0:
            return 0
        
        autocov = np.mean((values[:-lag] - mean) * (values[lag:] - mean))
        return autocov / var
    
    def _extract_seasonality(
        self,
        data: pd.DataFrame,
        date_col: str,
        value_cols: List[str]
    ) -> Dict[str, float]:
        """Extract seasonal patterns."""
        features = {}
        
        data = data.copy()
        data['day_of_week'] = pd.to_datetime(data[date_col]).dt.dayofweek
        data['is_weekend'] = data['day_of_week'].isin([5, 6]).astype(int)
        data['month'] = pd.to_datetime(data[date_col]).dt.month
        
        for col in value_cols:
            if col not in data.columns:
                continue
            
            # Weekend vs weekday difference
            weekend_mean = data[data['is_weekend'] == 1][col].mean()
            weekday_mean = data[data['is_weekend'] == 0][col].mean()
            
            if not np.isnan(weekend_mean) and not np.isnan(weekday_mean):
                features[f'{col}_weekend_effect'] = weekend_mean - weekday_mean
            
            # Day of week variability
            dow_means = data.groupby('day_of_week')[col].mean()
            if len(dow_means) > 1:
                features[f'{col}_dow_variability'] = dow_means.std()
        
        return features
    
    def _calculate_engagement(
        self,
        data: pd.DataFrame,
        date_col: str,
        reference_date: datetime
    ) -> Dict[str, float]:
        """Calculate engagement/adherence features."""
        dates = pd.to_datetime(data[date_col])
        
        # Days with data
        unique_dates = dates.dt.date.nunique()
        
        # Date range
        date_range = (dates.max() - dates.min()).days + 1
        
        # Coverage
        coverage = unique_dates / date_range if date_range > 0 else 0
        
        # Gaps
        sorted_dates = sorted(dates.dt.date.unique())
        if len(sorted_dates) > 1:
            gaps = [
                (sorted_dates[i+1] - sorted_dates[i]).days 
                for i in range(len(sorted_dates)-1)
            ]
            max_gap = max(gaps)
            mean_gap = np.mean(gaps)
        else:
            max_gap = 0
            mean_gap = 0
        
        # Recency
        recency = (reference_date - dates.max()).days
        
        return {
            'engagement_coverage': coverage,
            'engagement_max_gap': max_gap,
            'engagement_mean_gap': mean_gap,
            'engagement_recency': recency,
            'engagement_total_days': unique_dates
        }


class ChangePointDetector:
    """
    Detect significant changes in behavioral patterns.
    Useful for identifying lifestyle modifications.
    """
    
    def __init__(self, min_segment_length: int = 7, threshold: float = 2.0):
        """
        Initialize change point detector.
        
        Args:
            min_segment_length: Minimum segment length
            threshold: Threshold for change detection (in std units)
        """
        self.min_segment_length = min_segment_length
        self.threshold = threshold
    
    def detect_changes(
        self,
        values: np.ndarray,
        dates: np.ndarray = None
    ) -> List[Dict[str, Any]]:
        """
        Detect change points in a time series.
        
        Args:
            values: Time series values
            dates: Optional dates for each value
        
        Returns:
            List of detected change points
        """
        if len(values) < 2 * self.min_segment_length:
            return []
        
        change_points = []
        
        # CUSUM-based detection
        mean = values.mean()
        std = values.std()
        
        if std == 0:
            return []
        
        # Cumulative sum of deviations
        cusum_pos = np.zeros(len(values))
        cusum_neg = np.zeros(len(values))
        
        for i in range(1, len(values)):
            cusum_pos[i] = max(0, cusum_pos[i-1] + (values[i] - mean) / std - 0.5)
            cusum_neg[i] = min(0, cusum_neg[i-1] + (values[i] - mean) / std + 0.5)
            
            if cusum_pos[i] > self.threshold:
                change_points.append({
                    'index': i,
                    'date': dates[i] if dates is not None else None,
                    'direction': 'increase',
                    'magnitude': cusum_pos[i]
                })
                cusum_pos[i] = 0
            
            if cusum_neg[i] < -self.threshold:
                change_points.append({
                    'index': i,
                    'date': dates[i] if dates is not None else None,
                    'direction': 'decrease',
                    'magnitude': abs(cusum_neg[i])
                })
                cusum_neg[i] = 0
        
        return change_points
    
    def segment_time_series(
        self,
        values: np.ndarray,
        dates: np.ndarray = None
    ) -> List[Dict[str, Any]]:
        """
        Segment time series based on change points.
        
        Args:
            values: Time series values
            dates: Optional dates
        
        Returns:
            List of segments with statistics
        """
        change_points = self.detect_changes(values, dates)
        
        # Get change point indices
        cp_indices = [0] + [cp['index'] for cp in change_points] + [len(values)]
        
        segments = []
        for i in range(len(cp_indices) - 1):
            start = cp_indices[i]
            end = cp_indices[i + 1]
            
            segment_values = values[start:end]
            
            segments.append({
                'start_idx': start,
                'end_idx': end,
                'start_date': dates[start] if dates is not None else None,
                'end_date': dates[end-1] if dates is not None else None,
                'length': end - start,
                'mean': segment_values.mean(),
                'std': segment_values.std(),
                'trend': np.polyfit(range(len(segment_values)), segment_values, 1)[0]
                         if len(segment_values) > 1 else 0
            })
        
        return segments


class BehavioralPatternAnalyzer:
    """
    Analyze behavioral patterns from transaction and wearable data.
    Identifies healthy/unhealthy behavior clusters.
    """
    
    def __init__(self):
        """Initialize pattern analyzer."""
        self.patterns = {}
    
    def analyze_transaction_patterns(
        self,
        transactions: pd.DataFrame,
        id_col: str = 'participant_id',
        date_col: str = 'date',
        category_col: str = 'category',
        amount_col: str = 'amount',
        health_score_col: str = 'health_score'
    ) -> pd.DataFrame:
        """
        Analyze longitudinal transaction patterns.
        
        Args:
            transactions: Transaction data
            id_col: ID column
            date_col: Date column
            category_col: Category column
            amount_col: Amount column
            health_score_col: Health score column
        
        Returns:
            DataFrame with pattern features
        """
        features_list = []
        
        for pid in transactions[id_col].unique():
            participant_trans = transactions[transactions[id_col] == pid].copy()
            participant_trans[date_col] = pd.to_datetime(participant_trans[date_col])
            participant_trans = participant_trans.sort_values(date_col)
            
            features = {id_col: pid}
            
            # Weekly aggregation
            participant_trans['week'] = participant_trans[date_col].dt.isocalendar().week
            weekly = participant_trans.groupby('week').agg({
                amount_col: 'sum',
                health_score_col: 'mean'
            }).reset_index()
            
            # Spending trajectory
            if len(weekly) >= 4:
                spending_trend = np.polyfit(
                    range(len(weekly)), weekly[amount_col].values, 1
                )[0]
                health_trend = np.polyfit(
                    range(len(weekly)), weekly[health_score_col].values, 1
                )[0]
            else:
                spending_trend = 0
                health_trend = 0
            
            features['spending_trend'] = spending_trend
            features['health_score_trend'] = health_trend
            
            # Category switching
            categories = participant_trans[category_col].values
            if len(categories) > 1:
                switches = (categories[1:] != categories[:-1]).sum()
                features['category_switches'] = switches / len(categories)
            else:
                features['category_switches'] = 0
            
            # Healthy vs unhealthy spending ratio over time
            if health_score_col in participant_trans.columns:
                healthy_mask = participant_trans[health_score_col] > 0
                
                # First half vs second half
                mid_point = len(participant_trans) // 2
                
                first_half_healthy = participant_trans.iloc[:mid_point][healthy_mask.iloc[:mid_point]][amount_col].sum()
                first_half_total = participant_trans.iloc[:mid_point][amount_col].sum()
                
                second_half_healthy = participant_trans.iloc[mid_point:][healthy_mask.iloc[mid_point:]][amount_col].sum()
                second_half_total = participant_trans.iloc[mid_point:][amount_col].sum()
                
                first_ratio = first_half_healthy / first_half_total if first_half_total > 0 else 0
                second_ratio = second_half_healthy / second_half_total if second_half_total > 0 else 0
                
                features['healthy_spending_ratio_change'] = second_ratio - first_ratio
            
            features_list.append(features)
        
        return pd.DataFrame(features_list)
    
    def analyze_wearable_patterns(
        self,
        wearables: pd.DataFrame,
        id_col: str = 'participant_id',
        date_col: str = 'date'
    ) -> pd.DataFrame:
        """
        Analyze longitudinal wearable patterns.
        
        Args:
            wearables: Wearable data
            id_col: ID column
            date_col: Date column
        
        Returns:
            DataFrame with pattern features
        """
        # Metrics to analyze
        metrics = ['steps', 'active_minutes', 'resting_heart_rate', 
                   'sleep_duration_hours', 'sleep_quality_score', 'stress_score']
        metrics = [m for m in metrics if m in wearables.columns]
        
        extractor = LongitudinalFeatureExtractor(
            time_windows=[7, 30, 90],
            trend_windows=[30, 90]
        )
        
        return extractor.extract_temporal_features(
            wearables,
            id_col=id_col,
            date_col=date_col,
            value_cols=metrics
        )
    
    def identify_behavior_clusters(
        self,
        features: pd.DataFrame,
        n_clusters: int = 4
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Cluster participants by behavioral patterns.
        
        Args:
            features: Feature DataFrame
            n_clusters: Number of clusters
        
        Returns:
            Tuple of (cluster labels, cluster descriptions)
        """
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        
        # Select numeric features
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        X = features[numeric_cols].fillna(0).values
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Cluster
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        # Describe clusters
        cluster_descriptions = {}
        for i in range(n_clusters):
            mask = labels == i
            cluster_means = features[numeric_cols][mask].mean()
            overall_means = features[numeric_cols].mean()
            
            # Find distinguishing features
            diff = (cluster_means - overall_means) / (overall_means.abs() + 1e-10)
            top_features = diff.abs().nlargest(5).index.tolist()
            
            cluster_descriptions[i] = {
                'size': mask.sum(),
                'distinguishing_features': {
                    f: {'cluster_mean': cluster_means[f], 'diff_from_overall': diff[f]}
                    for f in top_features
                }
            }
        
        return labels, cluster_descriptions


if __name__ == "__main__":
    # Test longitudinal features
    print("=== Longitudinal Feature Extraction Test ===")
    
    # Generate sample longitudinal data
    np.random.seed(42)
    n_participants = 100
    n_days = 180
    
    data = []
    for pid in range(n_participants):
        base_steps = np.random.normal(7000, 2000)
        trend = np.random.normal(0, 10)  # Daily trend
        
        for day in range(n_days):
            date = datetime(2024, 1, 1) + timedelta(days=day)
            steps = max(0, base_steps + trend * day + np.random.normal(0, 1000))
            hr = np.random.normal(72, 8)
            sleep = np.random.normal(7, 1)
            
            data.append({
                'participant_id': pid,
                'date': date,
                'steps': steps,
                'resting_heart_rate': hr,
                'sleep_hours': sleep
            })
    
    df = pd.DataFrame(data)
    print(f"Generated data: {len(df)} records for {n_participants} participants")
    
    # Extract features
    extractor = LongitudinalFeatureExtractor()
    features = extractor.extract_temporal_features(
        df,
        value_cols=['steps', 'resting_heart_rate', 'sleep_hours']
    )
    
    print(f"\nExtracted {len(features.columns)} features")
    print(f"Sample features: {list(features.columns)[:10]}")
    
    # Test change point detection
    print("\n=== Change Point Detection ===")
    detector = ChangePointDetector(threshold=3.0)
    
    # Create data with change point
    values = np.concatenate([
        np.random.normal(100, 10, 50),
        np.random.normal(130, 10, 50)
    ])
    
    changes = detector.detect_changes(values)
    print(f"Detected {len(changes)} change points")
    for cp in changes:
        print(f"  Index {cp['index']}: {cp['direction']} (magnitude: {cp['magnitude']:.2f})")
