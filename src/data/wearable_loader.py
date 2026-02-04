"""
Wearable/Fitbit Data Loader for CVD Risk Prediction.

Loads and processes wearable device data (Fitbit, accelerometer) to extract
physical activity, sleep, and heart rate features relevant to cardiovascular health.

Supports:
- PMData (Simula) dataset
- Fitbit Fitness Tracker data
- Generic accelerometer data
- Synthetic wearable data generation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# CVD risk thresholds for wearable metrics
CVD_THRESHOLDS = {
    'resting_hr_high': 80,  # bpm
    'resting_hr_low': 50,
    'steps_sedentary': 5000,
    'steps_active': 10000,
    'sleep_low': 6,  # hours
    'sleep_high': 9,
    'mvpa_recommended': 150,  # minutes/week
    'sedentary_high': 8,  # hours/day
}


class WearableLoader:
    """
    Load and process wearable device data for CVD risk prediction.
    
    Extracts features including:
    - Physical activity (steps, MVPA, sedentary time)
    - Sleep (duration, efficiency, consistency)
    - Heart rate (resting HR, HRV proxy)
    - Activity patterns (morning/evening, weekday/weekend)
    """
    
    def __init__(self, data_path: Optional[str] = None, data_type: str = 'pmdata'):
        """
        Initialize wearable loader.
        
        Args:
            data_path: Path to wearable dataset directory
            data_type: Type of data ('pmdata', 'fitbit', 'accelerometer')
        """
        self.data_path = Path(data_path) if data_path else None
        self.data_type = data_type
        self.daily_data = None
        self.user_features = None
        
    def load(self, use_synthetic: bool = True, 
             n_users: int = 1000,
             n_days: int = 90) -> pd.DataFrame:
        """
        Load wearable data or generate synthetic equivalent.
        
        Args:
            use_synthetic: Generate synthetic data if real data unavailable
            n_users: Number of users for synthetic data
            n_days: Number of days per user for synthetic data
            
        Returns:
            DataFrame with daily wearable metrics
        """
        if self.data_path and self.data_path.exists():
            return self._load_real_data()
        elif use_synthetic:
            logger.info(f"Generating synthetic wearable data for {n_users} users")
            return self._generate_synthetic_data(n_users, n_days)
        else:
            raise FileNotFoundError(
                "Wearable data not found. Download PMData or use synthetic=True"
            )
    
    def _load_real_data(self) -> pd.DataFrame:
        """Load real wearable data based on data_type."""
        if self.data_type == 'pmdata':
            return self._load_pmdata()
        elif self.data_type == 'fitbit':
            return self._load_fitbit()
        else:
            return self._load_generic()
    
    def _load_pmdata(self) -> pd.DataFrame:
        """Load PMData (Simula) dataset."""
        logger.info(f"Loading PMData from {self.data_path}")
        
        # PMData structure: participant folders with daily summaries
        all_data = []
        
        for participant_dir in self.data_path.iterdir():
            if not participant_dir.is_dir():
                continue
                
            user_id = participant_dir.name
            
            # Load daily activity
            activity_file = participant_dir / 'fitbit' / 'daily_activity.csv'
            if activity_file.exists():
                activity = pd.read_csv(activity_file)
                activity['user_id'] = user_id
                all_data.append(activity)
        
        if all_data:
            self.daily_data = pd.concat(all_data, ignore_index=True)
        else:
            logger.warning("No PMData found, generating synthetic")
            self.daily_data = self._generate_synthetic_data(100, 90)
            
        return self.daily_data
    
    def _load_fitbit(self) -> pd.DataFrame:
        """Load generic Fitbit export data."""
        logger.info(f"Loading Fitbit data from {self.data_path}")
        
        # Try common Fitbit export formats
        daily_file = self.data_path / 'daily_activity.csv'
        if daily_file.exists():
            self.daily_data = pd.read_csv(daily_file)
            return self.daily_data
        
        # Fallback to synthetic
        logger.warning("Fitbit data not found, generating synthetic")
        return self._generate_synthetic_data(100, 90)
    
    def _load_generic(self) -> pd.DataFrame:
        """Load generic accelerometer/wearable data."""
        csv_files = list(self.data_path.glob('*.csv'))
        if csv_files:
            self.daily_data = pd.read_csv(csv_files[0])
            return self.daily_data
        
        return self._generate_synthetic_data(100, 90)
    
    def _generate_synthetic_data(self, n_users: int, n_days: int) -> pd.DataFrame:
        """
        Generate synthetic wearable data mimicking Fitbit patterns.
        
        Based on published population statistics for:
        - Daily steps, activity minutes
        - Sleep duration and efficiency
        - Resting heart rate
        """
        np.random.seed(42)
        
        data = []
        start_date = datetime(2023, 1, 1)
        
        for user_id in range(1, n_users + 1):
            # User-level characteristics (stable traits)
            user_baseline_steps = np.random.normal(8000, 3000)
            user_baseline_sleep = np.random.normal(7.2, 0.8)
            user_baseline_hr = np.random.normal(68, 10)
            user_activity_level = np.random.choice(['low', 'moderate', 'high'], 
                                                    p=[0.3, 0.5, 0.2])
            
            activity_multiplier = {'low': 0.7, 'moderate': 1.0, 'high': 1.4}[user_activity_level]
            
            for day in range(n_days):
                date = start_date + timedelta(days=day)
                dow = date.weekday()
                is_weekend = dow >= 5
                
                # Daily variation
                daily_var = np.random.normal(0, 0.15)
                weekend_effect = 0.9 if is_weekend else 1.0
                
                # Steps (with day-of-week patterns)
                steps = max(500, int(
                    user_baseline_steps * activity_multiplier * 
                    weekend_effect * (1 + daily_var)
                ))
                
                # Distance (km) - roughly 0.7m per step
                distance = steps * 0.0007
                
                # Calories
                calories_base = 1800 + 400 * (user_activity_level == 'high')
                calories = int(calories_base + steps * 0.04 + np.random.normal(0, 100))
                
                # Activity minutes
                sedentary_mins = int(np.clip(np.random.normal(600, 120), 300, 900))
                lightly_active = int(np.clip(np.random.normal(200, 60), 30, 400))
                fairly_active = int(max(0, steps / 150 + np.random.normal(0, 10)))
                very_active = int(max(0, (steps - 8000) / 200 + np.random.normal(0, 5))) if steps > 8000 else 0
                
                # MVPA (moderate-vigorous physical activity)
                mvpa_minutes = fairly_active + very_active
                
                # Sleep
                sleep_duration = max(3, min(12, 
                    user_baseline_sleep * (1.1 if is_weekend else 1.0) + 
                    np.random.normal(0, 0.5)
                ))
                sleep_efficiency = np.random.beta(8, 2) * 100  # 0-100%
                
                # Sleep stages (approximate)
                deep_sleep_pct = np.random.beta(3, 7) * 0.3  # ~15-20%
                rem_sleep_pct = np.random.beta(4, 6) * 0.3   # ~20-25%
                light_sleep_pct = 1 - deep_sleep_pct - rem_sleep_pct
                
                # Heart rate
                resting_hr = max(40, min(100, 
                    user_baseline_hr + np.random.normal(0, 3)
                ))
                
                # HRV proxy (RMSSD approximation) - inversely related to resting HR
                hrv_proxy = max(10, 100 - resting_hr + np.random.normal(0, 10))
                
                # Active heart rate zones
                fat_burn_mins = int(fairly_active * 0.8)
                cardio_mins = int(very_active * 0.6)
                peak_mins = int(very_active * 0.2)
                
                data.append({
                    'user_id': user_id,
                    'date': date.strftime('%Y-%m-%d'),
                    'day_of_week': dow,
                    'is_weekend': int(is_weekend),
                    
                    # Activity
                    'steps': steps,
                    'distance_km': round(distance, 2),
                    'calories': calories,
                    'sedentary_minutes': sedentary_mins,
                    'lightly_active_minutes': lightly_active,
                    'fairly_active_minutes': fairly_active,
                    'very_active_minutes': very_active,
                    'mvpa_minutes': mvpa_minutes,
                    
                    # Sleep
                    'sleep_duration_hours': round(sleep_duration, 2),
                    'sleep_efficiency': round(sleep_efficiency, 1),
                    'deep_sleep_pct': round(deep_sleep_pct * 100, 1),
                    'rem_sleep_pct': round(rem_sleep_pct * 100, 1),
                    'light_sleep_pct': round(light_sleep_pct * 100, 1),
                    
                    # Heart rate
                    'resting_hr': int(resting_hr),
                    'hrv_proxy': round(hrv_proxy, 1),
                    'fat_burn_minutes': fat_burn_mins,
                    'cardio_minutes': cardio_mins,
                    'peak_minutes': peak_mins
                })
        
        self.daily_data = pd.DataFrame(data)
        logger.info(f"Generated {len(self.daily_data)} daily records for {n_users} users")
        
        return self.daily_data
    
    def extract_user_features(self) -> pd.DataFrame:
        """
        Extract CVD-relevant features aggregated per user.
        
        Returns:
            DataFrame with user-level wearable features
        """
        if self.daily_data is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        # Aggregate by user
        user_agg = self.daily_data.groupby('user_id').agg({
            # Activity metrics
            'steps': ['mean', 'std', 'min', 'max'],
            'mvpa_minutes': ['mean', 'sum'],
            'sedentary_minutes': 'mean',
            'calories': 'mean',
            
            # Sleep metrics
            'sleep_duration_hours': ['mean', 'std'],
            'sleep_efficiency': 'mean',
            'deep_sleep_pct': 'mean',
            
            # Heart rate metrics
            'resting_hr': ['mean', 'std'],
            'hrv_proxy': 'mean',
            
            # Counts
            'date': 'count'
        })
        
        # Flatten column names
        user_agg.columns = [
            'avg_steps', 'std_steps', 'min_steps', 'max_steps',
            'avg_mvpa', 'total_mvpa',
            'avg_sedentary',
            'avg_calories',
            'avg_sleep', 'std_sleep',
            'avg_sleep_efficiency',
            'avg_deep_sleep_pct',
            'avg_resting_hr', 'std_resting_hr',
            'avg_hrv',
            'n_days'
        ]
        
        user_agg = user_agg.reset_index()
        
        # Calculate derived features
        
        # Weekly MVPA (extrapolated)
        user_agg['weekly_mvpa'] = user_agg['avg_mvpa'] * 7
        
        # Activity consistency (lower std = more consistent)
        user_agg['step_consistency'] = 1 - (user_agg['std_steps'] / (user_agg['avg_steps'] + 1)).clip(0, 1)
        
        # Sleep consistency
        user_agg['sleep_consistency'] = 1 - (user_agg['std_sleep'] / (user_agg['avg_sleep'] + 0.1)).clip(0, 1)
        
        # Risk indicators
        user_agg['is_sedentary'] = (user_agg['avg_steps'] < CVD_THRESHOLDS['steps_sedentary']).astype(int)
        user_agg['is_active'] = (user_agg['avg_steps'] >= CVD_THRESHOLDS['steps_active']).astype(int)
        user_agg['meets_mvpa_guidelines'] = (user_agg['weekly_mvpa'] >= CVD_THRESHOLDS['mvpa_recommended']).astype(int)
        user_agg['poor_sleep'] = (
            (user_agg['avg_sleep'] < CVD_THRESHOLDS['sleep_low']) | 
            (user_agg['avg_sleep'] > CVD_THRESHOLDS['sleep_high'])
        ).astype(int)
        user_agg['elevated_resting_hr'] = (user_agg['avg_resting_hr'] > CVD_THRESHOLDS['resting_hr_high']).astype(int)
        
        # Activity score (0-100)
        user_agg['activity_score'] = (
            (user_agg['avg_steps'] / 10000).clip(0, 1) * 40 +
            (user_agg['weekly_mvpa'] / 150).clip(0, 1) * 30 +
            user_agg['step_consistency'] * 15 +
            (1 - user_agg['avg_sedentary'] / 720).clip(0, 1) * 15
        ).round(1)
        
        # Sleep score (0-100)
        user_agg['sleep_score'] = (
            (1 - abs(user_agg['avg_sleep'] - 7.5) / 3).clip(0, 1) * 40 +
            (user_agg['avg_sleep_efficiency'] / 100) * 30 +
            user_agg['sleep_consistency'] * 20 +
            (user_agg['avg_deep_sleep_pct'] / 25).clip(0, 1) * 10
        ).round(1)
        
        # Heart health score (0-100)
        user_agg['heart_score'] = (
            (1 - abs(user_agg['avg_resting_hr'] - 60) / 40).clip(0, 1) * 50 +
            (user_agg['avg_hrv'] / 50).clip(0, 1) * 30 +
            (1 - user_agg['std_resting_hr'] / 10).clip(0, 1) * 20
        ).round(1)
        
        # Overall wearable health score
        user_agg['wearable_health_score'] = (
            user_agg['activity_score'] * 0.4 +
            user_agg['sleep_score'] * 0.35 +
            user_agg['heart_score'] * 0.25
        ).round(1)
        
        self.user_features = user_agg
        logger.info(f"Extracted features for {len(user_agg)} users")
        
        return user_agg
    
    def get_cvd_features(self) -> Tuple[np.ndarray, List[str]]:
        """
        Get feature matrix for CVD risk prediction.
        
        Returns:
            Tuple of (feature_matrix, feature_names)
        """
        if self.user_features is None:
            self.extract_user_features()
        
        feature_cols = [
            'avg_steps', 'avg_mvpa', 'avg_sedentary', 'weekly_mvpa',
            'step_consistency', 'avg_sleep', 'avg_sleep_efficiency',
            'sleep_consistency', 'avg_deep_sleep_pct',
            'avg_resting_hr', 'avg_hrv',
            'activity_score', 'sleep_score', 'heart_score',
            'wearable_health_score'
        ]
        
        X = self.user_features[feature_cols].values
        X = np.nan_to_num(X, nan=0.0)
        
        return X, feature_cols
    
    def generate_synthetic_outcomes(self,
                                     demographics: Optional[pd.DataFrame] = None
                                     ) -> pd.DataFrame:
        """
        Generate synthetic CVD outcomes based on wearable patterns.
        
        Args:
            demographics: Optional demographic data to incorporate
            
        Returns:
            DataFrame with user features and CVD outcomes
        """
        if self.user_features is None:
            self.extract_user_features()
        
        df = self.user_features.copy()
        n = len(df)
        
        # Generate synthetic demographics if not provided
        if demographics is None:
            df['age'] = np.random.normal(50, 15, n).clip(25, 80).astype(int)
            df['sex'] = np.random.binomial(1, 0.48, n)
            df['bmi'] = np.random.normal(27, 5, n).clip(18, 45)
        else:
            df = df.merge(demographics, on='user_id', how='left')
        
        # Calculate CVD risk based on wearable metrics and demographics
        risk_score = (
            0.03 * (df['age'] - 30) / 50 +
            0.08 * df['sex'] +
            0.04 * (df['bmi'] - 20) / 25 +
            0.10 * df['is_sedentary'] -
            0.08 * df['meets_mvpa_guidelines'] +
            0.06 * df['poor_sleep'] +
            0.08 * df['elevated_resting_hr'] -
            0.05 * (df['wearable_health_score'] / 100)
        )
        
        # Convert to probability
        prob = 1 / (1 + np.exp(-4 * (risk_score - 0.12)))
        df['cvd_risk_prob'] = prob
        df['cvd_outcome'] = np.random.binomial(1, prob)
        
        # Generate time-to-event for survival analysis
        baseline_hazard = 0.005
        hazard = baseline_hazard * np.exp(4 * risk_score)
        df['time_to_event'] = np.random.exponential(1 / hazard).clip(0.5, 15)
        df['event_observed'] = df['cvd_outcome']
        
        return df
    
    def get_temporal_features(self, user_id: int) -> pd.DataFrame:
        """
        Get temporal (time-series) features for a specific user.
        
        Args:
            user_id: User ID to get temporal data for
            
        Returns:
            DataFrame with daily time-series features
        """
        if self.daily_data is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        user_data = self.daily_data[self.daily_data['user_id'] == user_id].copy()
        user_data = user_data.sort_values('date')
        
        # Add rolling features
        user_data['steps_7d_avg'] = user_data['steps'].rolling(7, min_periods=1).mean()
        user_data['sleep_7d_avg'] = user_data['sleep_duration_hours'].rolling(7, min_periods=1).mean()
        user_data['hr_7d_avg'] = user_data['resting_hr'].rolling(7, min_periods=1).mean()
        
        # Trends
        user_data['steps_trend'] = user_data['steps'].diff(7)
        user_data['sleep_trend'] = user_data['sleep_duration_hours'].diff(7)
        
        return user_data


def create_wearable_cvd_dataset(
    data_path: Optional[str] = None,
    n_users: int = 1000,
    n_days: int = 90
) -> Dict[str, Any]:
    """
    Convenience function to create wearable-based CVD dataset.
    
    Args:
        data_path: Path to wearable data (None for synthetic)
        n_users: Number of users for synthetic data
        n_days: Days per user for synthetic data
        
    Returns:
        Dictionary with data and features
    """
    loader = WearableLoader(data_path)
    daily_data = loader.load(use_synthetic=(data_path is None), 
                             n_users=n_users, n_days=n_days)
    
    features_df = loader.extract_user_features()
    outcomes_df = loader.generate_synthetic_outcomes()
    
    X, feature_names = loader.get_cvd_features()
    y = outcomes_df['cvd_outcome'].values
    
    return {
        'daily_data': daily_data,
        'user_features': features_df,
        'outcomes': outcomes_df,
        'X': X,
        'y': y,
        'feature_names': feature_names,
        'time_to_event': outcomes_df['time_to_event'].values,
        'event_observed': outcomes_df['event_observed'].values
    }


if __name__ == "__main__":
    print("=== Testing Wearable Loader ===")
    
    # Test with synthetic data
    result = create_wearable_cvd_dataset(n_users=500, n_days=60)
    
    print(f"\nDataset Summary:")
    print(f"  Users: {len(result['user_features'])}")
    print(f"  Daily records: {len(result['daily_data'])}")
    print(f"  Features: {result['X'].shape[1]}")
    print(f"  Feature names: {result['feature_names']}")
    print(f"  CVD event rate: {result['y'].mean():.2%}")
    
    print(f"\nSample user features:")
    print(result['user_features'][['user_id', 'avg_steps', 'avg_sleep', 
                                    'avg_resting_hr', 'wearable_health_score']].head())
