"""
Feature extraction from wearable device data.
Converts raw daily metrics into aggregated health features.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WearableFeatureExtractor:
    """Extract features from wearable device data."""
    
    # Recommended health thresholds
    THRESHOLDS = {
        'steps_goal': 10000,
        'active_minutes_goal': 30,
        'sleep_min': 7.0,
        'sleep_max': 9.0,
        'resting_hr_healthy_max': 70,
        'hrv_healthy_min': 50,
        'stress_healthy_max': 40,
    }
    
    def __init__(self, aggregation_windows: List[int] = None):
        """
        Initialize feature extractor.
        
        Args:
            aggregation_windows: List of days for rolling aggregations
        """
        self.aggregation_windows = aggregation_windows or [7, 30, 90]
    
    def extract_features(
        self,
        wearables: pd.DataFrame,
        participant_ids: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Extract comprehensive features from wearable data.
        
        Args:
            wearables: DataFrame with daily wearable records
            participant_ids: Optional list of participant IDs to process
        
        Returns:
            DataFrame with one row per participant and extracted features
        """
        if participant_ids is None:
            participant_ids = wearables['participant_id'].unique()
        
        logger.info(f"Extracting wearable features for {len(participant_ids)} participants")
        
        features_list = []
        
        for pid in participant_ids:
            participant_data = wearables[wearables['participant_id'] == pid]
            
            if len(participant_data) == 0:
                continue
            
            features = {'participant_id': pid}
            
            # Activity features
            features.update(self._extract_activity_features(participant_data))
            
            # Heart rate features
            features.update(self._extract_heart_rate_features(participant_data))
            
            # Sleep features
            features.update(self._extract_sleep_features(participant_data))
            
            # Stress features
            features.update(self._extract_stress_features(participant_data))
            
            # Goal achievement features
            features.update(self._extract_goal_features(participant_data))
            
            # Consistency features
            features.update(self._extract_consistency_features(participant_data))
            
            # Trend features
            features.update(self._extract_trend_features(participant_data))
            
            features_list.append(features)
        
        df = pd.DataFrame(features_list)
        logger.info(f"Extracted {len(df.columns) - 1} features for {len(df)} participants")
        
        return df
    
    def _extract_activity_features(self, data: pd.DataFrame) -> Dict:
        """Extract physical activity features."""
        features = {}
        
        # Steps
        if 'steps' in data.columns:
            steps = data['steps']
            features['avg_daily_steps'] = steps.mean()
            features['std_daily_steps'] = steps.std()
            features['median_daily_steps'] = steps.median()
            features['max_daily_steps'] = steps.max()
            features['min_daily_steps'] = steps.min()
            features['total_steps'] = steps.sum()
            
            # Percentiles
            features['steps_25th_percentile'] = steps.quantile(0.25)
            features['steps_75th_percentile'] = steps.quantile(0.75)
            features['steps_iqr'] = features['steps_75th_percentile'] - features['steps_25th_percentile']
        
        # Active minutes
        if 'active_minutes' in data.columns:
            active = data['active_minutes']
            features['avg_active_minutes'] = active.mean()
            features['std_active_minutes'] = active.std()
            features['total_active_minutes'] = active.sum()
            features['max_active_minutes'] = active.max()
            
            # Days meeting activity goal
            features['pct_days_active_goal'] = (active >= self.THRESHOLDS['active_minutes_goal']).mean()
        
        return features
    
    def _extract_heart_rate_features(self, data: pd.DataFrame) -> Dict:
        """Extract heart rate related features."""
        features = {}
        
        # Resting heart rate
        if 'resting_heart_rate' in data.columns:
            rhr = data['resting_heart_rate']
            features['avg_resting_hr'] = rhr.mean()
            features['std_resting_hr'] = rhr.std()
            features['min_resting_hr'] = rhr.min()
            features['max_resting_hr'] = rhr.max()
            features['resting_hr_range'] = rhr.max() - rhr.min()
            
            # Healthy resting HR days
            features['pct_healthy_resting_hr'] = (rhr <= self.THRESHOLDS['resting_hr_healthy_max']).mean()
        
        # Average heart rate
        if 'avg_heart_rate' in data.columns:
            avg_hr = data['avg_heart_rate']
            features['avg_daily_hr'] = avg_hr.mean()
            features['std_daily_hr'] = avg_hr.std()
        
        # Max heart rate
        if 'max_heart_rate' in data.columns:
            max_hr = data['max_heart_rate']
            features['avg_max_hr'] = max_hr.mean()
            features['highest_max_hr'] = max_hr.max()
        
        # Heart rate variability
        if 'hrv_ms' in data.columns:
            hrv = data['hrv_ms']
            features['avg_hrv'] = hrv.mean()
            features['std_hrv'] = hrv.std()
            features['min_hrv'] = hrv.min()
            features['max_hrv'] = hrv.max()
            
            # Healthy HRV days
            features['pct_healthy_hrv'] = (hrv >= self.THRESHOLDS['hrv_healthy_min']).mean()
        
        return features
    
    def _extract_sleep_features(self, data: pd.DataFrame) -> Dict:
        """Extract sleep related features."""
        features = {}
        
        # Sleep duration
        if 'sleep_duration_hours' in data.columns:
            sleep = data['sleep_duration_hours']
            features['avg_sleep_duration'] = sleep.mean()
            features['std_sleep_duration'] = sleep.std()
            features['min_sleep_duration'] = sleep.min()
            features['max_sleep_duration'] = sleep.max()
            
            # Optimal sleep (7-9 hours)
            optimal_sleep = (sleep >= self.THRESHOLDS['sleep_min']) & (sleep <= self.THRESHOLDS['sleep_max'])
            features['pct_optimal_sleep'] = optimal_sleep.mean()
            
            # Sleep deficit
            features['avg_sleep_deficit'] = (self.THRESHOLDS['sleep_min'] - sleep).clip(lower=0).mean()
            
            # Sleep excess
            features['avg_sleep_excess'] = (sleep - self.THRESHOLDS['sleep_max']).clip(lower=0).mean()
        
        # Sleep quality
        if 'sleep_quality_score' in data.columns:
            quality = data['sleep_quality_score']
            features['avg_sleep_quality'] = quality.mean()
            features['std_sleep_quality'] = quality.std()
            features['min_sleep_quality'] = quality.min()
            
            # Good sleep quality days (>70)
            features['pct_good_sleep_quality'] = (quality >= 70).mean()
        
        # Deep sleep
        if 'deep_sleep_pct' in data.columns:
            deep = data['deep_sleep_pct']
            features['avg_deep_sleep_pct'] = deep.mean()
            features['std_deep_sleep_pct'] = deep.std()
            
            # Good deep sleep (>15%)
            features['pct_good_deep_sleep'] = (deep >= 15).mean()
        
        return features
    
    def _extract_stress_features(self, data: pd.DataFrame) -> Dict:
        """Extract stress related features."""
        features = {}
        
        if 'stress_score' in data.columns:
            stress = data['stress_score']
            features['avg_stress_score'] = stress.mean()
            features['std_stress_score'] = stress.std()
            features['max_stress_score'] = stress.max()
            features['min_stress_score'] = stress.min()
            
            # Low stress days
            features['pct_low_stress_days'] = (stress <= self.THRESHOLDS['stress_healthy_max']).mean()
            
            # High stress days
            features['pct_high_stress_days'] = (stress >= 70).mean()
        
        return features
    
    def _extract_goal_features(self, data: pd.DataFrame) -> Dict:
        """Extract goal achievement features."""
        features = {}
        
        # Steps goal
        if 'steps' in data.columns:
            steps_goal_met = data['steps'] >= self.THRESHOLDS['steps_goal']
            features['pct_steps_goal_met'] = steps_goal_met.mean()
            
            # Consecutive days meeting goal
            features['max_consecutive_steps_goal'] = self._max_consecutive_true(steps_goal_met)
        
        # Combined health score
        health_indicators = []
        
        if 'steps' in data.columns:
            health_indicators.append(data['steps'] >= self.THRESHOLDS['steps_goal'])
        if 'sleep_duration_hours' in data.columns:
            optimal_sleep = (data['sleep_duration_hours'] >= 7) & (data['sleep_duration_hours'] <= 9)
            health_indicators.append(optimal_sleep)
        if 'stress_score' in data.columns:
            health_indicators.append(data['stress_score'] <= 40)
        
        if health_indicators:
            daily_health_score = sum(ind.astype(int) for ind in health_indicators) / len(health_indicators)
            features['avg_daily_health_score'] = daily_health_score.mean()
            features['pct_all_goals_met'] = (daily_health_score == 1.0).mean()
        
        return features
    
    def _extract_consistency_features(self, data: pd.DataFrame) -> Dict:
        """Extract consistency and regularity features."""
        features = {}
        
        # Steps consistency (coefficient of variation)
        if 'steps' in data.columns:
            steps = data['steps']
            features['steps_cv'] = steps.std() / steps.mean() if steps.mean() > 0 else 0
            features['steps_consistency'] = 1 / (1 + features['steps_cv'])
        
        # Sleep consistency
        if 'sleep_duration_hours' in data.columns:
            sleep = data['sleep_duration_hours']
            features['sleep_cv'] = sleep.std() / sleep.mean() if sleep.mean() > 0 else 0
            features['sleep_consistency'] = 1 / (1 + features['sleep_cv'])
        
        # Heart rate consistency
        if 'resting_heart_rate' in data.columns:
            rhr = data['resting_heart_rate']
            features['rhr_cv'] = rhr.std() / rhr.mean() if rhr.mean() > 0 else 0
            features['rhr_consistency'] = 1 / (1 + features['rhr_cv'])
        
        # Overall consistency score
        consistency_scores = [
            features.get('steps_consistency', 0.5),
            features.get('sleep_consistency', 0.5),
            features.get('rhr_consistency', 0.5)
        ]
        features['overall_consistency'] = np.mean(consistency_scores)
        
        return features
    
    def _extract_trend_features(self, data: pd.DataFrame) -> Dict:
        """Extract trend features over time."""
        features = {}
        
        if 'date' not in data.columns:
            return features
        
        data = data.copy()
        data['date'] = pd.to_datetime(data['date'])
        data = data.sort_values('date')
        
        n = len(data)
        if n < 14:  # Need at least 2 weeks for trend
            return features
        
        # Split into first and second half
        mid = n // 2
        first_half = data.iloc[:mid]
        second_half = data.iloc[mid:]
        
        # Steps trend
        if 'steps' in data.columns:
            first_steps = first_half['steps'].mean()
            second_steps = second_half['steps'].mean()
            features['steps_trend'] = (second_steps - first_steps) / first_steps if first_steps > 0 else 0
            features['steps_improving'] = int(features['steps_trend'] > 0.05)
        
        # Sleep trend
        if 'sleep_duration_hours' in data.columns:
            first_sleep = first_half['sleep_duration_hours'].mean()
            second_sleep = second_half['sleep_duration_hours'].mean()
            features['sleep_trend'] = second_sleep - first_sleep
        
        # Resting HR trend (decreasing is good)
        if 'resting_heart_rate' in data.columns:
            first_rhr = first_half['resting_heart_rate'].mean()
            second_rhr = second_half['resting_heart_rate'].mean()
            features['rhr_trend'] = second_rhr - first_rhr
            features['rhr_improving'] = int(features['rhr_trend'] < -1)
        
        # HRV trend (increasing is good)
        if 'hrv_ms' in data.columns:
            first_hrv = first_half['hrv_ms'].mean()
            second_hrv = second_half['hrv_ms'].mean()
            features['hrv_trend'] = second_hrv - first_hrv
            features['hrv_improving'] = int(features['hrv_trend'] > 2)
        
        # Stress trend (decreasing is good)
        if 'stress_score' in data.columns:
            first_stress = first_half['stress_score'].mean()
            second_stress = second_half['stress_score'].mean()
            features['stress_trend'] = second_stress - first_stress
            features['stress_improving'] = int(features['stress_trend'] < -3)
        
        return features
    
    def _max_consecutive_true(self, series: pd.Series) -> int:
        """Calculate maximum consecutive True values in a boolean series."""
        if len(series) == 0:
            return 0
        
        max_consecutive = 0
        current_consecutive = 0
        
        for val in series:
            if val:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        
        return max_consecutive
    
    def extract_windowed_features(
        self,
        wearables: pd.DataFrame,
        reference_date: Optional[pd.Timestamp] = None
    ) -> pd.DataFrame:
        """
        Extract features for multiple time windows.
        
        Args:
            wearables: Wearable DataFrame
            reference_date: Reference date for windows
        
        Returns:
            DataFrame with windowed features
        """
        if reference_date is None:
            reference_date = pd.to_datetime(wearables['date']).max()
        
        all_features = []
        
        for pid in wearables['participant_id'].unique():
            participant_data = wearables[wearables['participant_id'] == pid].copy()
            participant_data['date'] = pd.to_datetime(participant_data['date'])
            
            features = {'participant_id': pid}
            
            for window in self.aggregation_windows:
                cutoff_date = reference_date - timedelta(days=window)
                windowed_data = participant_data[participant_data['date'] >= cutoff_date]
                
                if len(windowed_data) > 0:
                    window_features = self._extract_activity_features(windowed_data)
                    window_features.update(self._extract_heart_rate_features(windowed_data))
                    window_features.update(self._extract_sleep_features(windowed_data))
                    
                    # Prefix with window
                    for key, value in window_features.items():
                        features[f'{key}_{window}d'] = value
            
            all_features.append(features)
        
        return pd.DataFrame(all_features)


if __name__ == "__main__":
    from src.data.synthetic_generator import SyntheticDataGenerator
    
    # Generate test data
    generator = SyntheticDataGenerator()
    dataset = generator.generate_complete_dataset(n_participants=100, days=180)
    
    # Extract features
    extractor = WearableFeatureExtractor()
    features = extractor.extract_features(dataset['wearables'])
    
    print("\n=== Wearable Features ===")
    print(f"Shape: {features.shape}")
    print(f"\nFeature columns:\n{list(features.columns)}")
    print(f"\nSample statistics:")
    print(features.describe())
