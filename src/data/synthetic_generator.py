"""
Synthetic data generator for retail transaction and wearable metrics.
Generates realistic behavioral data correlated with CVD risk factors.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """Generate synthetic retail transaction and wearable data."""
    
    # Food categories with health impact scores (-1 to 1, negative = unhealthy)
    FOOD_CATEGORIES = {
        'fruits_vegetables': {'health_score': 0.9, 'avg_spend': 50, 'std_spend': 20},
        'whole_grains': {'health_score': 0.7, 'avg_spend': 30, 'std_spend': 15},
        'lean_protein': {'health_score': 0.6, 'avg_spend': 60, 'std_spend': 25},
        'dairy': {'health_score': 0.3, 'avg_spend': 40, 'std_spend': 15},
        'processed_foods': {'health_score': -0.5, 'avg_spend': 45, 'std_spend': 20},
        'fast_food': {'health_score': -0.7, 'avg_spend': 80, 'std_spend': 40},
        'sugary_drinks': {'health_score': -0.8, 'avg_spend': 25, 'std_spend': 15},
        'alcohol': {'health_score': -0.4, 'avg_spend': 50, 'std_spend': 35},
        'tobacco': {'health_score': -1.0, 'avg_spend': 60, 'std_spend': 30},
        'supplements': {'health_score': 0.4, 'avg_spend': 35, 'std_spend': 20},
        'fitness_equipment': {'health_score': 0.8, 'avg_spend': 100, 'std_spend': 80},
        'pharmacy': {'health_score': 0.0, 'avg_spend': 45, 'std_spend': 30},
    }
    
    def __init__(self, random_seed: int = 42):
        """Initialize generator with random seed."""
        self.random_seed = random_seed
        np.random.seed(random_seed)
    
    def generate_participant_profiles(
        self,
        n_participants: int = 1000,
        include_cvd_outcome: bool = True
    ) -> pd.DataFrame:
        """
        Generate synthetic participant demographic and health profiles.
        
        Args:
            n_participants: Number of participants to generate
            include_cvd_outcome: Whether to include CVD outcome variable
        
        Returns:
            DataFrame with participant profiles
        """
        logger.info(f"Generating {n_participants} participant profiles")
        
        # Demographics
        age = np.random.normal(52, 14, n_participants).clip(25, 80).astype(int)
        gender = np.random.binomial(1, 0.48, n_participants)  # 1 = male
        income_level = np.random.choice(
            ['low', 'medium', 'high'],
            n_participants,
            p=[0.3, 0.5, 0.2]
        )
        
        # Health baseline (influenced by age)
        base_health = np.random.beta(5, 3, n_participants) - 0.1 * (age - 40) / 40
        base_health = base_health.clip(0.1, 0.95)
        
        # Lifestyle factors (correlated with health)
        smoker = np.random.binomial(1, 0.3 - 0.2 * base_health)
        exercise_propensity = base_health + np.random.normal(0, 0.15, n_participants)
        exercise_propensity = exercise_propensity.clip(0, 1)
        
        diet_quality_base = base_health + np.random.normal(0, 0.2, n_participants)
        diet_quality_base = diet_quality_base.clip(0, 1)
        
        # Clinical measurements
        bmi = 22 + 12 * (1 - base_health) + np.random.normal(0, 3, n_participants)
        bmi = bmi.clip(16, 45)
        
        systolic_bp = 110 + 40 * (1 - base_health) + np.random.normal(0, 10, n_participants)
        systolic_bp = systolic_bp.clip(90, 200)
        
        total_cholesterol = 170 + 80 * (1 - base_health) + np.random.normal(0, 20, n_participants)
        total_cholesterol = total_cholesterol.clip(120, 350)
        
        hdl = 60 - 20 * (1 - base_health) + np.random.normal(0, 10, n_participants)
        hdl = hdl.clip(25, 90)
        
        fasting_glucose = 85 + 50 * (1 - base_health) + np.random.normal(0, 15, n_participants)
        fasting_glucose = fasting_glucose.clip(60, 250)
        
        profiles = pd.DataFrame({
            'participant_id': range(n_participants),
            'age': age,
            'gender': gender,
            'income_level': income_level,
            'base_health_score': base_health,
            'smoker': smoker,
            'exercise_propensity': exercise_propensity,
            'diet_quality_base': diet_quality_base,
            'bmi': bmi,
            'systolic_bp': systolic_bp,
            'total_cholesterol': total_cholesterol,
            'hdl_cholesterol': hdl,
            'fasting_glucose': fasting_glucose,
        })
        
        if include_cvd_outcome:
            # Generate CVD outcome based on risk factors
            risk_score = (
                0.04 * (age - 25) / 55 +
                0.08 * gender +
                0.15 * smoker +
                0.06 * (bmi - 18) / 27 +
                0.08 * (systolic_bp - 90) / 110 +
                0.05 * (total_cholesterol - 120) / 230 -
                0.04 * (hdl - 25) / 65 +
                0.1 * (fasting_glucose > 126).astype(int) -
                0.08 * exercise_propensity -
                0.06 * diet_quality_base
            )
            
            cvd_prob = 1 / (1 + np.exp(-5 * (risk_score - 0.15)))
            profiles['cvd_outcome'] = np.random.binomial(1, cvd_prob)
            profiles['cvd_risk_score'] = risk_score
        
        return profiles
    
    def generate_transaction_data(
        self,
        profiles: pd.DataFrame,
        days: int = 365,
        transactions_per_week: Tuple[int, int] = (3, 8)
    ) -> pd.DataFrame:
        """
        Generate synthetic retail transaction data for participants.
        
        Args:
            profiles: Participant profiles DataFrame
            days: Number of days of transaction history
            transactions_per_week: Min and max transactions per week
        
        Returns:
            DataFrame with transaction records
        """
        logger.info(f"Generating transaction data for {len(profiles)} participants over {days} days")
        
        transactions = []
        start_date = datetime.now() - timedelta(days=days)
        
        for _, participant in profiles.iterrows():
            pid = participant['participant_id']
            diet_quality = participant['diet_quality_base']
            income = participant['income_level']
            is_smoker = participant['smoker']
            exercise_prop = participant['exercise_propensity']
            
            # Income affects spending multiplier
            income_mult = {'low': 0.6, 'medium': 1.0, 'high': 1.5}[income]
            
            # Generate weekly transactions
            for week in range(days // 7):
                n_transactions = np.random.randint(*transactions_per_week)
                
                for _ in range(n_transactions):
                    # Random day within week
                    day_offset = week * 7 + np.random.randint(0, 7)
                    trans_date = start_date + timedelta(days=day_offset)
                    
                    # Select category based on lifestyle
                    category = self._select_category(
                        diet_quality, is_smoker, exercise_prop
                    )
                    
                    # Generate amount
                    cat_info = self.FOOD_CATEGORIES[category]
                    amount = np.random.normal(
                        cat_info['avg_spend'] * income_mult,
                        cat_info['std_spend']
                    )
                    amount = max(5, amount)  # Minimum $5
                    
                    transactions.append({
                        'participant_id': pid,
                        'transaction_date': trans_date,
                        'category': category,
                        'amount': round(amount, 2),
                        'health_score': cat_info['health_score']
                    })
        
        df = pd.DataFrame(transactions)
        logger.info(f"Generated {len(df)} transactions")
        return df
    
    def _select_category(
        self,
        diet_quality: float,
        is_smoker: int,
        exercise_propensity: float
    ) -> str:
        """Select transaction category based on lifestyle factors."""
        
        # Base probabilities
        probs = {
            'fruits_vegetables': 0.15 + 0.15 * diet_quality,
            'whole_grains': 0.08 + 0.08 * diet_quality,
            'lean_protein': 0.12 + 0.05 * diet_quality,
            'dairy': 0.10,
            'processed_foods': 0.15 - 0.10 * diet_quality,
            'fast_food': 0.12 - 0.10 * diet_quality,
            'sugary_drinks': 0.08 - 0.06 * diet_quality,
            'alcohol': 0.06,
            'tobacco': 0.08 * is_smoker,
            'supplements': 0.03 + 0.04 * exercise_propensity,
            'fitness_equipment': 0.02 + 0.05 * exercise_propensity,
            'pharmacy': 0.05,
        }
        
        # Normalize
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}
        
        categories = list(probs.keys())
        probabilities = list(probs.values())
        
        return np.random.choice(categories, p=probabilities)
    
    def generate_wearable_data(
        self,
        profiles: pd.DataFrame,
        days: int = 365
    ) -> pd.DataFrame:
        """
        Generate synthetic wearable device data for participants.
        
        Args:
            profiles: Participant profiles DataFrame
            days: Number of days of wearable data
        
        Returns:
            DataFrame with daily wearable metrics
        """
        logger.info(f"Generating wearable data for {len(profiles)} participants over {days} days")
        
        records = []
        start_date = datetime.now() - timedelta(days=days)
        
        for _, participant in profiles.iterrows():
            pid = participant['participant_id']
            age = participant['age']
            exercise_prop = participant['exercise_propensity']
            base_health = participant['base_health_score']
            bmi = participant['bmi']
            
            # Base metrics influenced by profile
            base_steps = 5000 + 8000 * exercise_prop
            base_resting_hr = 75 - 15 * base_health + 0.2 * (bmi - 22)
            base_sleep = 6.5 + 1.5 * base_health
            
            for day in range(days):
                date = start_date + timedelta(days=day)
                
                # Weekend effect
                is_weekend = date.weekday() >= 5
                weekend_mult = 0.9 if is_weekend else 1.0
                
                # Daily variation
                daily_var = np.random.normal(1, 0.2)
                
                # Steps
                steps = int(base_steps * weekend_mult * daily_var)
                steps = max(500, min(30000, steps))
                
                # Active minutes
                active_minutes = int(steps / 100 + np.random.normal(0, 10))
                active_minutes = max(0, min(300, active_minutes))
                
                # Heart rate metrics
                resting_hr = int(base_resting_hr + np.random.normal(0, 5))
                resting_hr = max(45, min(100, resting_hr))
                
                avg_hr = resting_hr + 10 + active_minutes / 10
                max_hr = avg_hr + 40 + np.random.normal(0, 15)
                
                # Heart rate variability (higher is better)
                hrv = 50 + 30 * base_health - 0.3 * age + np.random.normal(0, 10)
                hrv = max(10, min(120, hrv))
                
                # Sleep metrics
                sleep_duration = base_sleep + np.random.normal(0, 0.8)
                sleep_duration = max(3, min(12, sleep_duration))
                
                # Sleep quality (0-100)
                sleep_quality = 50 + 40 * base_health + np.random.normal(0, 15)
                sleep_quality = max(0, min(100, sleep_quality))
                
                # Deep sleep percentage
                deep_sleep_pct = 15 + 10 * base_health - 0.1 * age + np.random.normal(0, 5)
                deep_sleep_pct = max(5, min(35, deep_sleep_pct))
                
                # Stress score (lower is better)
                stress_score = 50 - 30 * base_health + np.random.normal(0, 15)
                stress_score = max(0, min(100, stress_score))
                
                records.append({
                    'participant_id': pid,
                    'date': date.date(),
                    'steps': steps,
                    'active_minutes': active_minutes,
                    'resting_heart_rate': resting_hr,
                    'avg_heart_rate': int(avg_hr),
                    'max_heart_rate': int(max_hr),
                    'hrv_ms': round(hrv, 1),
                    'sleep_duration_hours': round(sleep_duration, 2),
                    'sleep_quality_score': round(sleep_quality, 1),
                    'deep_sleep_pct': round(deep_sleep_pct, 1),
                    'stress_score': round(stress_score, 1),
                })
        
        df = pd.DataFrame(records)
        logger.info(f"Generated {len(df)} wearable records")
        return df
    
    def generate_complete_dataset(
        self,
        n_participants: int = 1000,
        days: int = 365
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate complete synthetic dataset with all components.
        
        Args:
            n_participants: Number of participants
            days: Days of behavioral data
        
        Returns:
            Dictionary with profiles, transactions, and wearable DataFrames
        """
        logger.info(f"Generating complete dataset: {n_participants} participants, {days} days")
        
        profiles = self.generate_participant_profiles(n_participants)
        transactions = self.generate_transaction_data(profiles, days)
        wearables = self.generate_wearable_data(profiles, days)
        
        return {
            'profiles': profiles,
            'transactions': transactions,
            'wearables': wearables
        }
    
    def save_dataset(
        self,
        dataset: Dict[str, pd.DataFrame],
        output_dir: str = "data/synthetic"
    ):
        """Save generated dataset to CSV files."""
        from pathlib import Path
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for name, df in dataset.items():
            filepath = output_path / f"{name}.csv"
            df.to_csv(filepath, index=False)
            logger.info(f"Saved {name} to {filepath}")


if __name__ == "__main__":
    # Generate and save synthetic dataset
    generator = SyntheticDataGenerator(random_seed=42)
    
    print("\n=== Generating Complete Synthetic Dataset ===")
    dataset = generator.generate_complete_dataset(
        n_participants=1000,
        days=365
    )
    
    print("\n=== Dataset Summary ===")
    for name, df in dataset.items():
        print(f"\n{name}:")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {list(df.columns)}")
    
    # Save to files
    generator.save_dataset(dataset)
    
    print("\n=== CVD Outcome Distribution ===")
    print(dataset['profiles']['cvd_outcome'].value_counts())
