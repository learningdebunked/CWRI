"""
UK Biobank Data Loader for CVD Risk Prediction.

Handles loading and preprocessing of UK Biobank data including:
- Baseline clinical measurements
- Food purchase/dietary data
- Physical activity metrics
- Cardiovascular outcomes with follow-up

Note: Actual UK Biobank data requires approved access.
This module provides the interface and synthetic data generation
that mimics UK Biobank structure for development/testing.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UKBiobankFieldCodes:
    """UK Biobank field codes for relevant variables."""
    
    # Demographics
    AGE_RECRUITMENT = 21003
    SEX = 31
    ETHNICITY = 21000
    TOWNSEND_DEPRIVATION = 189
    
    # Physical measurements
    BMI = 21001
    WAIST_CIRCUMFERENCE = 48
    HIP_CIRCUMFERENCE = 49
    STANDING_HEIGHT = 50
    WEIGHT = 21002
    
    # Blood pressure
    SYSTOLIC_BP_AUTO = 4080
    DIASTOLIC_BP_AUTO = 4079
    SYSTOLIC_BP_MANUAL = 93
    DIASTOLIC_BP_MANUAL = 94
    
    # Blood biomarkers
    TOTAL_CHOLESTEROL = 30690
    HDL_CHOLESTEROL = 30760
    LDL_CHOLESTEROL = 30780
    TRIGLYCERIDES = 30870
    GLUCOSE = 30740
    HBA1C = 30750
    CRP = 30710
    
    # Lifestyle
    SMOKING_STATUS = 20116
    ALCOHOL_FREQUENCY = 1558
    PHYSICAL_ACTIVITY_IPAQ = 22032
    SLEEP_DURATION = 1160
    
    # Diet (24-hour recall)
    DIET_YESTERDAY = 100020
    FRUIT_INTAKE = 1309
    VEGETABLE_INTAKE = 1289
    PROCESSED_MEAT = 1349
    OILY_FISH = 1329
    
    # Medical history
    DIABETES_DIAGNOSED = 2443
    HYPERTENSION_DIAGNOSED = 6150
    CVD_FAMILY_HISTORY = 20107
    
    # Outcomes (ICD-10 codes)
    CVD_OUTCOMES = ['I20', 'I21', 'I22', 'I23', 'I24', 'I25',  # IHD
                    'I60', 'I61', 'I62', 'I63', 'I64',  # Stroke
                    'I50']  # Heart failure


class UKBiobankLoader:
    """
    Load and preprocess UK Biobank data for CVD risk prediction.
    
    Supports both real UK Biobank data (if available) and synthetic
    data generation that mimics the UK Biobank structure.
    """
    
    def __init__(
        self,
        data_path: Optional[str] = None,
        use_synthetic: bool = True,
        random_seed: int = 42
    ):
        """
        Initialize UK Biobank loader.
        
        Args:
            data_path: Path to UK Biobank data files
            use_synthetic: Generate synthetic data if real data unavailable
            random_seed: Random seed for reproducibility
        """
        self.data_path = Path(data_path) if data_path else None
        self.use_synthetic = use_synthetic
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        self.field_codes = UKBiobankFieldCodes()
        self.data = None
        self.metadata = {}
    
    def load(
        self,
        n_participants: int = 42561,
        include_food_purchase: bool = True,
        include_wearables: bool = True,
        follow_up_years: float = 8.2
    ) -> Dict[str, pd.DataFrame]:
        """
        Load UK Biobank data or generate synthetic equivalent.
        
        Args:
            n_participants: Number of participants (paper: 42,561)
            include_food_purchase: Include food purchase data
            include_wearables: Include accelerometer data
            follow_up_years: Median follow-up duration (paper: 8.2 years)
            
        Returns:
            Dictionary with DataFrames for each data type
        """
        if self.data_path and self.data_path.exists():
            logger.info(f"Loading UK Biobank data from {self.data_path}")
            return self._load_real_data()
        elif self.use_synthetic:
            logger.info(f"Generating synthetic UK Biobank-like data (n={n_participants})")
            return self._generate_synthetic_data(
                n_participants, 
                include_food_purchase,
                include_wearables,
                follow_up_years
            )
        else:
            raise FileNotFoundError(
                "UK Biobank data not found and synthetic generation disabled"
            )
    
    def _load_real_data(self) -> Dict[str, pd.DataFrame]:
        """Load real UK Biobank data from files."""
        # This would implement actual UK Biobank file parsing
        # UK Biobank typically provides data in .tab or .csv format
        raise NotImplementedError(
            "Real UK Biobank loading requires approved data access. "
            "Use synthetic data for development."
        )
    
    def _generate_synthetic_data(
        self,
        n_participants: int,
        include_food_purchase: bool,
        include_wearables: bool,
        follow_up_years: float
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate synthetic data mimicking UK Biobank structure.
        
        Based on published UK Biobank summary statistics and
        known CVD risk factor distributions.
        """
        logger.info("Generating baseline characteristics...")
        baseline = self._generate_baseline(n_participants)
        
        logger.info("Generating clinical measurements...")
        clinical = self._generate_clinical_measurements(baseline)
        
        logger.info("Generating lifestyle factors...")
        lifestyle = self._generate_lifestyle_factors(baseline)
        
        data = {
            'baseline': baseline,
            'clinical': clinical,
            'lifestyle': lifestyle
        }
        
        if include_food_purchase:
            logger.info("Generating food purchase data...")
            data['food_purchase'] = self._generate_food_purchase_data(baseline)
        
        if include_wearables:
            logger.info("Generating accelerometer data...")
            data['accelerometer'] = self._generate_accelerometer_data(baseline)
        
        logger.info("Generating CVD outcomes with follow-up...")
        data['outcomes'] = self._generate_outcomes(
            baseline, clinical, lifestyle, follow_up_years
        )
        
        # Merge into combined dataset
        data['combined'] = self._merge_all_data(data)
        
        self.data = data
        self.metadata = {
            'n_participants': n_participants,
            'follow_up_years': follow_up_years,
            'data_type': 'synthetic',
            'generation_date': datetime.now().isoformat()
        }
        
        return data
    
    def _generate_baseline(self, n: int) -> pd.DataFrame:
        """Generate baseline demographic data."""
        # Age distribution (UK Biobank: 40-69 at recruitment)
        age = np.random.normal(56.5, 8.1, n).clip(40, 69).astype(int)
        
        # Sex (UK Biobank: ~54% female)
        sex = np.random.choice([0, 1], n, p=[0.54, 0.46])  # 0=female, 1=male
        
        # Ethnicity (UK Biobank: ~94% White British)
        ethnicity = np.random.choice(
            ['White', 'Asian', 'Black', 'Mixed', 'Other'],
            n,
            p=[0.94, 0.025, 0.02, 0.01, 0.005]
        )
        
        # Townsend deprivation index (mean ~-1.3, SD ~3.1)
        townsend = np.random.normal(-1.3, 3.1, n).clip(-6, 11)
        
        # Education level
        education = np.random.choice(
            ['Degree', 'A-levels', 'O-levels/GCSEs', 'None'],
            n,
            p=[0.33, 0.12, 0.35, 0.20]
        )
        
        # Employment status
        employment = np.random.choice(
            ['Employed', 'Retired', 'Unemployed', 'Other'],
            n,
            p=[0.58, 0.32, 0.05, 0.05]
        )
        
        return pd.DataFrame({
            'eid': range(1, n + 1),  # UK Biobank participant ID
            'age_recruitment': age,
            'sex': sex,
            'ethnicity': ethnicity,
            'townsend_deprivation': townsend,
            'education': education,
            'employment': employment,
            'recruitment_date': pd.date_range(
                start='2006-01-01', 
                periods=n, 
                freq='H'
            )[:n]
        })
    
    def _generate_clinical_measurements(self, baseline: pd.DataFrame) -> pd.DataFrame:
        """Generate clinical measurements correlated with demographics."""
        n = len(baseline)
        age = baseline['age_recruitment'].values
        sex = baseline['sex'].values
        deprivation = baseline['townsend_deprivation'].values
        
        # BMI (correlated with age, sex, deprivation)
        bmi_base = 27.4 + 0.05 * (age - 56) - 0.8 * sex + 0.15 * deprivation
        bmi = np.random.normal(bmi_base, 4.8, n).clip(15, 55)
        
        # Blood pressure (correlated with age, BMI)
        sbp_base = 130 + 0.5 * (age - 56) + 0.8 * (bmi - 27) + 5 * sex
        sbp = np.random.normal(sbp_base, 18, n).clip(85, 220)
        dbp = np.random.normal(sbp * 0.6, 10, n).clip(50, 130)
        
        # Cholesterol
        tc_base = 220 - 0.3 * (age - 56) + 10 * sex
        total_chol = np.random.normal(tc_base, 44, n).clip(100, 400)
        hdl = np.random.normal(55 - 10 * sex, 15, n).clip(20, 120)
        ldl = total_chol - hdl - np.random.normal(30, 15, n)
        triglycerides = np.random.lognormal(4.7, 0.5, n).clip(30, 800)
        
        # Glucose and HbA1c
        glucose = np.random.normal(5.1, 1.2, n).clip(3, 20)
        hba1c = np.random.normal(35, 6, n).clip(20, 100)  # mmol/mol
        
        # Inflammatory markers
        crp = np.random.lognormal(0.5, 1.0, n).clip(0.1, 50)
        
        # Waist/hip measurements
        waist = np.random.normal(90 + 10 * sex, 13, n).clip(50, 160)
        hip = np.random.normal(103 - 5 * sex, 10, n).clip(70, 160)
        
        return pd.DataFrame({
            'eid': baseline['eid'],
            'bmi': bmi.round(1),
            'systolic_bp': sbp.round(0).astype(int),
            'diastolic_bp': dbp.round(0).astype(int),
            'total_cholesterol': total_chol.round(1),
            'hdl_cholesterol': hdl.round(1),
            'ldl_cholesterol': ldl.round(1),
            'triglycerides': triglycerides.round(1),
            'glucose': glucose.round(2),
            'hba1c': hba1c.round(1),
            'crp': crp.round(2),
            'waist_circumference': waist.round(1),
            'hip_circumference': hip.round(1),
            'waist_hip_ratio': (waist / hip).round(3)
        })
    
    def _generate_lifestyle_factors(self, baseline: pd.DataFrame) -> pd.DataFrame:
        """Generate lifestyle factors."""
        n = len(baseline)
        age = baseline['age_recruitment'].values
        deprivation = baseline['townsend_deprivation'].values
        
        # Smoking status (correlated with deprivation)
        smoking_prob = 0.10 + 0.02 * deprivation
        smoking_prob = np.clip(smoking_prob, 0.05, 0.30)
        smoking = np.array([
            np.random.choice(
                ['Never', 'Previous', 'Current'],
                p=[0.55, 0.35 - p, p + 0.10]
            )
            for p in smoking_prob
        ])
        
        # Alcohol frequency
        alcohol = np.random.choice(
            ['Daily', '3-4/week', '1-2/week', '1-3/month', 'Never'],
            n,
            p=[0.20, 0.25, 0.25, 0.15, 0.15]
        )
        
        # Physical activity (MET-minutes/week)
        pa_base = 2500 - 20 * (age - 56) - 100 * deprivation
        physical_activity = np.random.exponential(pa_base.clip(500, 5000), n).clip(0, 15000)
        
        # Sleep duration
        sleep = np.random.normal(7.1, 1.1, n).clip(3, 12)
        
        # Diet quality score (0-100)
        diet_quality = np.random.beta(5, 3, n) * 100
        
        return pd.DataFrame({
            'eid': baseline['eid'],
            'smoking_status': smoking,
            'alcohol_frequency': alcohol,
            'physical_activity_met': physical_activity.round(0).astype(int),
            'sleep_duration': sleep.round(1),
            'diet_quality_score': diet_quality.round(1)
        })
    
    def _generate_food_purchase_data(self, baseline: pd.DataFrame) -> pd.DataFrame:
        """
        Generate food purchase data simulating retail transaction patterns.
        
        This mimics the integration of retail loyalty card data with
        health records as described in the paper.
        """
        n = len(baseline)
        deprivation = baseline['townsend_deprivation'].values
        
        # Monthly spending patterns by category (£)
        # Correlated with socioeconomic status
        
        base_spending = 400 - 20 * deprivation  # Total monthly food spend
        base_spending = base_spending.clip(150, 800)
        
        # Healthy food categories
        fruits_veg_pct = np.random.beta(4, 4, n) * 0.3  # 0-30%
        whole_grains_pct = np.random.beta(3, 5, n) * 0.15
        lean_protein_pct = np.random.beta(4, 4, n) * 0.2
        fish_pct = np.random.beta(2, 6, n) * 0.1
        
        # Unhealthy food categories
        processed_food_pct = np.random.beta(3, 4, n) * 0.25
        sugary_drinks_pct = np.random.beta(2, 6, n) * 0.1
        fast_food_pct = np.random.beta(2, 5, n) * 0.15
        alcohol_pct = np.random.beta(2, 5, n) * 0.15
        
        # Normalize to sum to ~1
        total_pct = (fruits_veg_pct + whole_grains_pct + lean_protein_pct + 
                     fish_pct + processed_food_pct + sugary_drinks_pct + 
                     fast_food_pct + alcohol_pct)
        
        # Calculate spending amounts
        fruits_veg = base_spending * fruits_veg_pct / total_pct
        whole_grains = base_spending * whole_grains_pct / total_pct
        lean_protein = base_spending * lean_protein_pct / total_pct
        fish = base_spending * fish_pct / total_pct
        processed_food = base_spending * processed_food_pct / total_pct
        sugary_drinks = base_spending * sugary_drinks_pct / total_pct
        fast_food = base_spending * fast_food_pct / total_pct
        alcohol = base_spending * alcohol_pct / total_pct
        
        # Derived metrics
        healthy_spending = fruits_veg + whole_grains + lean_protein + fish
        unhealthy_spending = processed_food + sugary_drinks + fast_food
        healthy_ratio = healthy_spending / (healthy_spending + unhealthy_spending + 0.01)
        
        # Diet diversity score
        categories_purchased = np.random.randint(5, 12, n)
        
        return pd.DataFrame({
            'eid': baseline['eid'],
            'monthly_food_spend': base_spending.round(2),
            'fruits_vegetables_spend': fruits_veg.round(2),
            'whole_grains_spend': whole_grains.round(2),
            'lean_protein_spend': lean_protein.round(2),
            'fish_spend': fish.round(2),
            'processed_food_spend': processed_food.round(2),
            'sugary_drinks_spend': sugary_drinks.round(2),
            'fast_food_spend': fast_food.round(2),
            'alcohol_spend': alcohol.round(2),
            'healthy_food_ratio': healthy_ratio.round(3),
            'unhealthy_food_ratio': (1 - healthy_ratio).round(3),
            'diet_diversity_score': categories_purchased,
            'transactions_per_month': np.random.poisson(12, n)
        })
    
    def _generate_accelerometer_data(self, baseline: pd.DataFrame) -> pd.DataFrame:
        """
        Generate accelerometer/wearable data.
        
        UK Biobank collected 7-day accelerometer data from ~100k participants.
        """
        n = len(baseline)
        age = baseline['age_recruitment'].values
        
        # Average acceleration (milli-g)
        avg_acceleration = np.random.normal(27, 8, n).clip(5, 60)
        avg_acceleration -= 0.2 * (age - 56)  # Decreases with age
        
        # Daily step count
        steps = np.random.normal(8000, 3500, n).clip(1000, 25000)
        steps -= 50 * (age - 56)
        
        # Moderate-vigorous physical activity (minutes/day)
        mvpa = np.random.exponential(30, n).clip(0, 180)
        
        # Sedentary time (hours/day)
        sedentary = np.random.normal(9, 2, n).clip(4, 16)
        
        # Sleep metrics from accelerometer
        sleep_duration_acc = np.random.normal(7.2, 1.0, n).clip(4, 11)
        sleep_efficiency = np.random.beta(8, 2, n) * 100
        
        # Activity patterns
        morning_activity = np.random.normal(25, 10, n).clip(5, 60)
        evening_activity = np.random.normal(22, 10, n).clip(5, 60)
        weekend_activity_ratio = np.random.normal(0.9, 0.2, n).clip(0.5, 1.5)
        
        return pd.DataFrame({
            'eid': baseline['eid'],
            'avg_acceleration_mg': avg_acceleration.round(2),
            'daily_steps': steps.round(0).astype(int),
            'mvpa_minutes': mvpa.round(1),
            'sedentary_hours': sedentary.round(1),
            'sleep_duration_acc': sleep_duration_acc.round(2),
            'sleep_efficiency': sleep_efficiency.round(1),
            'morning_activity': morning_activity.round(2),
            'evening_activity': evening_activity.round(2),
            'weekend_activity_ratio': weekend_activity_ratio.round(2),
            'wear_time_days': np.random.uniform(5, 7, n).round(1)
        })
    
    def _generate_outcomes(
        self,
        baseline: pd.DataFrame,
        clinical: pd.DataFrame,
        lifestyle: pd.DataFrame,
        follow_up_years: float
    ) -> pd.DataFrame:
        """
        Generate CVD outcomes with time-to-event data.
        
        Based on established CVD risk factors and UK Biobank
        event rates (~5-7% over 10 years).
        """
        n = len(baseline)
        
        # Merge risk factors
        age = baseline['age_recruitment'].values
        sex = baseline['sex'].values
        bmi = clinical['bmi'].values
        sbp = clinical['systolic_bp'].values
        tc = clinical['total_cholesterol'].values
        hdl = clinical['hdl_cholesterol'].values
        smoking = (lifestyle['smoking_status'] == 'Current').astype(int).values
        
        # Calculate baseline hazard using established risk factors
        # Based on Framingham/QRISK-like equations
        log_hazard = (
            0.04 * (age - 56) +
            0.5 * sex +
            0.02 * (bmi - 27) +
            0.015 * (sbp - 130) +
            0.005 * (tc - 220) -
            0.01 * (hdl - 55) +
            0.8 * smoking
        )
        
        # Convert to annual hazard rate
        baseline_hazard = 0.005  # ~5% over 10 years baseline
        hazard = baseline_hazard * np.exp(log_hazard)
        hazard = hazard.clip(0.001, 0.1)  # Reasonable bounds
        
        # Generate time-to-event using exponential distribution
        # Time in years
        event_time = np.random.exponential(1 / hazard)
        
        # Censoring at follow-up
        censoring_time = np.random.uniform(
            follow_up_years * 0.5, 
            follow_up_years * 1.5, 
            n
        )
        
        # Observed time is minimum of event and censoring
        observed_time = np.minimum(event_time, censoring_time)
        observed_time = observed_time.clip(0.1, follow_up_years * 1.5)
        
        # Event indicator (1 if event occurred before censoring)
        cvd_event = (event_time <= censoring_time).astype(int)
        
        # Specific CVD outcomes
        # Among those with events, assign specific diagnoses
        cvd_type = np.where(
            cvd_event == 1,
            np.random.choice(
                ['MI', 'Angina', 'Stroke', 'Heart_Failure', 'Other_CVD'],
                n,
                p=[0.35, 0.25, 0.20, 0.10, 0.10]
            ),
            'None'
        )
        
        # Death indicator (subset of CVD events)
        cvd_death = np.where(
            cvd_event == 1,
            np.random.binomial(1, 0.15, n),  # 15% case fatality
            0
        )
        
        return pd.DataFrame({
            'eid': baseline['eid'],
            'cvd_event': cvd_event,
            'cvd_type': cvd_type,
            'cvd_death': cvd_death,
            'time_to_event_years': observed_time.round(2),
            'censored': (1 - cvd_event),
            'follow_up_complete': (observed_time >= follow_up_years).astype(int)
        })
    
    def _merge_all_data(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Merge all data sources into a single DataFrame."""
        combined = data['baseline'].copy()
        
        for key in ['clinical', 'lifestyle', 'outcomes']:
            if key in data:
                combined = combined.merge(data[key], on='eid', how='left')
        
        if 'food_purchase' in data:
            combined = combined.merge(data['food_purchase'], on='eid', how='left')
        
        if 'accelerometer' in data:
            combined = combined.merge(data['accelerometer'], on='eid', how='left')
        
        return combined
    
    def get_feature_matrix(
        self,
        include_food: bool = True,
        include_accelerometer: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Get feature matrix and labels for modeling.
        
        Returns:
            Tuple of (X, y, feature_names)
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        combined = self.data['combined']
        
        # Select features
        feature_cols = [
            'age_recruitment', 'sex', 'townsend_deprivation',
            'bmi', 'systolic_bp', 'diastolic_bp',
            'total_cholesterol', 'hdl_cholesterol', 'ldl_cholesterol',
            'triglycerides', 'glucose', 'hba1c', 'crp',
            'waist_hip_ratio', 'physical_activity_met',
            'sleep_duration', 'diet_quality_score'
        ]
        
        # Encode categorical variables
        combined['smoking_current'] = (combined['smoking_status'] == 'Current').astype(int)
        combined['smoking_previous'] = (combined['smoking_status'] == 'Previous').astype(int)
        feature_cols.extend(['smoking_current', 'smoking_previous'])
        
        combined['alcohol_daily'] = (combined['alcohol_frequency'] == 'Daily').astype(int)
        feature_cols.append('alcohol_daily')
        
        if include_food and 'healthy_food_ratio' in combined.columns:
            food_cols = [
                'healthy_food_ratio', 'unhealthy_food_ratio',
                'diet_diversity_score', 'monthly_food_spend'
            ]
            feature_cols.extend(food_cols)
        
        if include_accelerometer and 'daily_steps' in combined.columns:
            acc_cols = [
                'daily_steps', 'mvpa_minutes', 'sedentary_hours',
                'sleep_efficiency', 'avg_acceleration_mg'
            ]
            feature_cols.extend(acc_cols)
        
        # Filter to available columns
        feature_cols = [c for c in feature_cols if c in combined.columns]
        
        X = combined[feature_cols].values
        y = combined['cvd_event'].values
        
        # Handle missing values
        X = np.nan_to_num(X, nan=0.0)
        
        return X, y, feature_cols
    
    def get_survival_data(self) -> pd.DataFrame:
        """Get data formatted for survival analysis."""
        if self.data is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        combined = self.data['combined']
        
        survival_df = combined[[
            'eid', 'time_to_event_years', 'cvd_event'
        ]].copy()
        survival_df.columns = ['eid', 'time', 'event']
        
        return survival_df
    
    def get_summary_statistics(self) -> pd.DataFrame:
        """Get summary statistics matching UK Biobank publications."""
        if self.data is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        combined = self.data['combined']
        
        stats = []
        
        # Continuous variables
        continuous_vars = [
            ('Age', 'age_recruitment'),
            ('BMI', 'bmi'),
            ('Systolic BP', 'systolic_bp'),
            ('Total Cholesterol', 'total_cholesterol'),
            ('HDL Cholesterol', 'hdl_cholesterol'),
            ('HbA1c', 'hba1c'),
            ('Physical Activity (MET)', 'physical_activity_met'),
            ('Sleep Duration', 'sleep_duration')
        ]
        
        for name, col in continuous_vars:
            if col in combined.columns:
                stats.append({
                    'Variable': name,
                    'Mean': combined[col].mean(),
                    'SD': combined[col].std(),
                    'Median': combined[col].median(),
                    'IQR': f"{combined[col].quantile(0.25):.1f}-{combined[col].quantile(0.75):.1f}"
                })
        
        # CVD outcomes
        cvd_rate = combined['cvd_event'].mean() * 100
        stats.append({
            'Variable': 'CVD Events',
            'Mean': combined['cvd_event'].sum(),
            'SD': np.nan,
            'Median': np.nan,
            'IQR': f"{cvd_rate:.1f}%"
        })
        
        return pd.DataFrame(stats)


def create_ukbiobank_like_dataset(
    n_participants: int = 42561,
    random_seed: int = 42
) -> Dict[str, Any]:
    """
    Convenience function to create UK Biobank-like dataset.
    
    Args:
        n_participants: Number of participants
        random_seed: Random seed
        
    Returns:
        Dictionary with data and metadata
    """
    loader = UKBiobankLoader(use_synthetic=True, random_seed=random_seed)
    data = loader.load(
        n_participants=n_participants,
        include_food_purchase=True,
        include_wearables=True,
        follow_up_years=8.2
    )
    
    X, y, feature_names = loader.get_feature_matrix()
    
    return {
        'data': data,
        'X': X,
        'y': y,
        'feature_names': feature_names,
        'metadata': loader.metadata,
        'summary': loader.get_summary_statistics()
    }
