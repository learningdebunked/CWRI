"""
Clinical Risk Score Calculators for CVD Risk Prediction.
Implements Framingham Risk Score, ASCVD Pooled Cohort Equations, and QRISK3.
Used for baseline comparison as described in the paper.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClinicalRiskScore(ABC):
    """Abstract base class for clinical risk scores."""
    
    @abstractmethod
    def calculate_risk(self, data: pd.DataFrame) -> np.ndarray:
        """Calculate risk scores for individuals."""
        pass
    
    @abstractmethod
    def get_required_variables(self) -> List[str]:
        """Get list of required input variables."""
        pass
    
    def validate_inputs(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate that required variables are present."""
        required = self.get_required_variables()
        missing = [v for v in required if v not in data.columns]
        return len(missing) == 0, missing


class FraminghamRiskScore(ClinicalRiskScore):
    """
    Framingham 10-Year CVD Risk Score.
    Based on the 2008 General Cardiovascular Risk Profile.
    
    Reference: D'Agostino et al. Circulation 2008;117:743-753
    """
    
    # Coefficients for men
    MALE_COEFFICIENTS = {
        'log_age': 3.06117,
        'log_total_chol': 1.12370,
        'log_hdl': -0.93263,
        'log_sbp_treated': 1.99881,
        'log_sbp_untreated': 1.93303,
        'smoking': 0.65451,
        'diabetes': 0.57367
    }
    MALE_MEAN_RISK = 23.9802
    MALE_BASELINE_SURVIVAL = 0.88936
    
    # Coefficients for women
    FEMALE_COEFFICIENTS = {
        'log_age': 2.32888,
        'log_total_chol': 1.20904,
        'log_hdl': -0.70833,
        'log_sbp_treated': 2.82263,
        'log_sbp_untreated': 2.76157,
        'smoking': 0.52873,
        'diabetes': 0.69154
    }
    FEMALE_MEAN_RISK = 26.1931
    FEMALE_BASELINE_SURVIVAL = 0.95012
    
    def get_required_variables(self) -> List[str]:
        return [
            'age', 'sex', 'total_cholesterol', 'hdl_cholesterol',
            'systolic_bp', 'bp_treatment', 'smoking', 'diabetes'
        ]
    
    def calculate_risk(self, data: pd.DataFrame) -> np.ndarray:
        """
        Calculate 10-year CVD risk using Framingham equation.
        
        Args:
            data: DataFrame with required variables
        
        Returns:
            Array of 10-year risk probabilities
        """
        n = len(data)
        risks = np.zeros(n)
        
        for i in range(n):
            row = data.iloc[i]
            
            age = row.get('age', 50)
            sex = row.get('sex', 0)  # 0=female, 1=male
            total_chol = row.get('total_cholesterol', 200)
            hdl = row.get('hdl_cholesterol', 50)
            sbp = row.get('systolic_bp', 120)
            bp_treated = row.get('bp_treatment', 0)
            smoking = row.get('smoking', 0)
            diabetes = row.get('diabetes', 0)
            
            # Ensure valid ranges
            age = np.clip(age, 30, 79)
            total_chol = np.clip(total_chol, 100, 400)
            hdl = np.clip(hdl, 20, 100)
            sbp = np.clip(sbp, 90, 200)
            
            if sex == 1:  # Male
                coef = self.MALE_COEFFICIENTS
                mean_risk = self.MALE_MEAN_RISK
                baseline = self.MALE_BASELINE_SURVIVAL
            else:  # Female
                coef = self.FEMALE_COEFFICIENTS
                mean_risk = self.FEMALE_MEAN_RISK
                baseline = self.FEMALE_BASELINE_SURVIVAL
            
            # Calculate risk score
            risk_score = (
                coef['log_age'] * np.log(age) +
                coef['log_total_chol'] * np.log(total_chol) +
                coef['log_hdl'] * np.log(hdl) +
                coef['smoking'] * smoking +
                coef['diabetes'] * diabetes
            )
            
            if bp_treated:
                risk_score += coef['log_sbp_treated'] * np.log(sbp)
            else:
                risk_score += coef['log_sbp_untreated'] * np.log(sbp)
            
            # Calculate 10-year risk
            risks[i] = 1 - baseline ** np.exp(risk_score - mean_risk)
        
        return np.clip(risks, 0, 1)
    
    def get_risk_category(self, risk: float) -> str:
        """Categorize risk level."""
        if risk < 0.05:
            return "Low"
        elif risk < 0.075:
            return "Borderline"
        elif risk < 0.20:
            return "Intermediate"
        else:
            return "High"


class ASCVDPooledCohort(ClinicalRiskScore):
    """
    ASCVD Pooled Cohort Equations (PCE) for 10-Year Risk.
    ACC/AHA 2013 Guidelines.
    
    Reference: Goff et al. Circulation 2014;129:S49-S73
    """
    
    # Coefficients by race and sex
    COEFFICIENTS = {
        'white_male': {
            'ln_age': 12.344,
            'ln_total_chol': 11.853,
            'ln_age_x_ln_total_chol': -2.664,
            'ln_hdl': -7.990,
            'ln_age_x_ln_hdl': 1.769,
            'ln_treated_sbp': 1.797,
            'ln_untreated_sbp': 1.764,
            'smoking': 7.837,
            'ln_age_x_smoking': -1.795,
            'diabetes': 0.658,
            'mean': 61.18,
            'baseline': 0.9144
        },
        'white_female': {
            'ln_age': -29.799,
            'ln_age_sq': 4.884,
            'ln_total_chol': 13.540,
            'ln_age_x_ln_total_chol': -3.114,
            'ln_hdl': -13.578,
            'ln_age_x_ln_hdl': 3.149,
            'ln_treated_sbp': 2.019,
            'ln_untreated_sbp': 1.957,
            'smoking': 7.574,
            'ln_age_x_smoking': -1.665,
            'diabetes': 0.661,
            'mean': -29.18,
            'baseline': 0.9665
        },
        'black_male': {
            'ln_age': 2.469,
            'ln_total_chol': 0.302,
            'ln_hdl': -0.307,
            'ln_treated_sbp': 1.916,
            'ln_untreated_sbp': 1.809,
            'smoking': 0.549,
            'diabetes': 0.645,
            'mean': 19.54,
            'baseline': 0.8954
        },
        'black_female': {
            'ln_age': 17.114,
            'ln_total_chol': 0.940,
            'ln_hdl': -18.920,
            'ln_age_x_ln_hdl': 4.475,
            'ln_treated_sbp': 29.291,
            'ln_age_x_ln_treated_sbp': -6.432,
            'ln_untreated_sbp': 27.820,
            'ln_age_x_ln_untreated_sbp': -6.087,
            'smoking': 0.691,
            'diabetes': 0.874,
            'mean': 86.61,
            'baseline': 0.9533
        }
    }
    
    def get_required_variables(self) -> List[str]:
        return [
            'age', 'sex', 'race', 'total_cholesterol', 'hdl_cholesterol',
            'systolic_bp', 'bp_treatment', 'smoking', 'diabetes'
        ]
    
    def calculate_risk(self, data: pd.DataFrame) -> np.ndarray:
        """
        Calculate 10-year ASCVD risk.
        
        Args:
            data: DataFrame with required variables
        
        Returns:
            Array of 10-year risk probabilities
        """
        n = len(data)
        risks = np.zeros(n)
        
        for i in range(n):
            row = data.iloc[i]
            
            age = np.clip(row.get('age', 50), 40, 79)
            sex = row.get('sex', 0)  # 0=female, 1=male
            race = row.get('race', 'white')  # 'white' or 'black'
            total_chol = np.clip(row.get('total_cholesterol', 200), 130, 320)
            hdl = np.clip(row.get('hdl_cholesterol', 50), 20, 100)
            sbp = np.clip(row.get('systolic_bp', 120), 90, 200)
            bp_treated = row.get('bp_treatment', 0)
            smoking = row.get('smoking', 0)
            diabetes = row.get('diabetes', 0)
            
            # Select coefficient set
            if race == 'black':
                key = 'black_male' if sex == 1 else 'black_female'
            else:
                key = 'white_male' if sex == 1 else 'white_female'
            
            coef = self.COEFFICIENTS[key]
            
            ln_age = np.log(age)
            ln_total_chol = np.log(total_chol)
            ln_hdl = np.log(hdl)
            ln_sbp = np.log(sbp)
            
            # Calculate individual sum
            ind_sum = coef.get('ln_age', 0) * ln_age
            ind_sum += coef.get('ln_age_sq', 0) * ln_age ** 2
            ind_sum += coef.get('ln_total_chol', 0) * ln_total_chol
            ind_sum += coef.get('ln_age_x_ln_total_chol', 0) * ln_age * ln_total_chol
            ind_sum += coef.get('ln_hdl', 0) * ln_hdl
            ind_sum += coef.get('ln_age_x_ln_hdl', 0) * ln_age * ln_hdl
            
            if bp_treated:
                ind_sum += coef.get('ln_treated_sbp', 0) * ln_sbp
                ind_sum += coef.get('ln_age_x_ln_treated_sbp', 0) * ln_age * ln_sbp
            else:
                ind_sum += coef.get('ln_untreated_sbp', 0) * ln_sbp
                ind_sum += coef.get('ln_age_x_ln_untreated_sbp', 0) * ln_age * ln_sbp
            
            ind_sum += coef.get('smoking', 0) * smoking
            ind_sum += coef.get('ln_age_x_smoking', 0) * ln_age * smoking
            ind_sum += coef.get('diabetes', 0) * diabetes
            
            # Calculate risk
            risks[i] = 1 - coef['baseline'] ** np.exp(ind_sum - coef['mean'])
        
        return np.clip(risks, 0, 1)


class QRISK3(ClinicalRiskScore):
    """
    QRISK3 Algorithm for 10-Year CVD Risk.
    Simplified implementation based on published algorithm.
    
    Reference: Hippisley-Cox et al. BMJ 2017;357:j2099
    """
    
    def get_required_variables(self) -> List[str]:
        return [
            'age', 'sex', 'ethnicity', 'smoking_status', 'diabetes_type',
            'family_history_cvd', 'chronic_kidney_disease', 'atrial_fibrillation',
            'bp_treatment', 'rheumatoid_arthritis', 'systolic_bp', 'systolic_bp_sd',
            'bmi', 'total_cholesterol_hdl_ratio', 'townsend_score'
        ]
    
    def calculate_risk(self, data: pd.DataFrame) -> np.ndarray:
        """
        Calculate 10-year CVD risk using QRISK3.
        Simplified implementation.
        
        Args:
            data: DataFrame with required variables
        
        Returns:
            Array of 10-year risk probabilities
        """
        n = len(data)
        risks = np.zeros(n)
        
        for i in range(n):
            row = data.iloc[i]
            
            age = np.clip(row.get('age', 50), 25, 84)
            sex = row.get('sex', 0)
            
            # Simplified risk calculation
            # Full QRISK3 has many more variables and interactions
            
            base_risk = 0.01  # Baseline 10-year risk
            
            # Age effect
            age_factor = np.exp(0.05 * (age - 50))
            
            # Sex effect
            sex_factor = 1.3 if sex == 1 else 1.0
            
            # Clinical factors
            smoking = row.get('smoking_status', 0)
            smoking_factor = 1 + 0.5 * smoking
            
            diabetes = row.get('diabetes_type', 0)
            diabetes_factor = 1 + 0.8 * min(diabetes, 1)
            
            family_history = row.get('family_history_cvd', 0)
            family_factor = 1 + 0.5 * family_history
            
            sbp = row.get('systolic_bp', 120)
            bp_factor = 1 + 0.01 * (sbp - 120)
            
            bmi = row.get('bmi', 25)
            bmi_factor = 1 + 0.02 * (bmi - 25)
            
            chol_ratio = row.get('total_cholesterol_hdl_ratio', 4)
            chol_factor = 1 + 0.1 * (chol_ratio - 4)
            
            # Combine factors
            risk = base_risk * age_factor * sex_factor * smoking_factor
            risk *= diabetes_factor * family_factor * bp_factor * bmi_factor * chol_factor
            
            risks[i] = min(risk, 1.0)
        
        return risks


class RiskScoreComparison:
    """Compare ML model with clinical risk scores."""
    
    def __init__(self):
        """Initialize comparison framework."""
        self.framingham = FraminghamRiskScore()
        self.ascvd = ASCVDPooledCohort()
        self.qrisk = QRISK3()
    
    def prepare_data_for_clinical_scores(
        self,
        data: pd.DataFrame,
        column_mapping: Dict[str, str] = None
    ) -> pd.DataFrame:
        """
        Prepare data with required columns for clinical scores.
        
        Args:
            data: Original data
            column_mapping: Mapping from original to required column names
        
        Returns:
            DataFrame with standardized column names
        """
        if column_mapping is None:
            column_mapping = {
                'age': 'age',
                'sex': 'sex',
                'gender': 'sex',
                'total_cholesterol': 'total_cholesterol',
                'hdl_cholesterol': 'hdl_cholesterol',
                'hdl': 'hdl_cholesterol',
                'systolic_bp': 'systolic_bp',
                'blood_pressure': 'systolic_bp',
                'smoking': 'smoking',
                'smoker': 'smoking',
                'diabetes': 'diabetes',
                'has_diabetes': 'diabetes',
                'bmi': 'bmi'
            }
        
        df = data.copy()
        
        for orig, new in column_mapping.items():
            if orig in df.columns and new not in df.columns:
                df[new] = df[orig]
        
        # Add defaults for missing columns
        if 'bp_treatment' not in df.columns:
            df['bp_treatment'] = 0
        if 'race' not in df.columns:
            df['race'] = 'white'
        if 'family_history_cvd' not in df.columns:
            df['family_history_cvd'] = 0
        
        return df
    
    def compare_models(
        self,
        data: pd.DataFrame,
        ml_predictions: np.ndarray,
        true_outcomes: np.ndarray,
        outcome_times: np.ndarray = None
    ) -> pd.DataFrame:
        """
        Compare ML model with clinical risk scores.
        
        Args:
            data: Feature data
            ml_predictions: ML model predicted probabilities
            true_outcomes: True binary outcomes
            outcome_times: Time to event (for survival analysis)
        
        Returns:
            DataFrame with comparison metrics
        """
        from sklearn.metrics import roc_auc_score, brier_score_loss
        
        # Prepare data
        df = self.prepare_data_for_clinical_scores(data)
        
        results = []
        
        # ML Model
        ml_auc = roc_auc_score(true_outcomes, ml_predictions)
        ml_brier = brier_score_loss(true_outcomes, ml_predictions)
        results.append({
            'Model': 'ML Model',
            'AUC-ROC': ml_auc,
            'Brier Score': ml_brier,
            'Calibration Slope': self._calibration_slope(true_outcomes, ml_predictions)
        })
        
        # Framingham
        try:
            fram_risk = self.framingham.calculate_risk(df)
            fram_auc = roc_auc_score(true_outcomes, fram_risk)
            fram_brier = brier_score_loss(true_outcomes, fram_risk)
            results.append({
                'Model': 'Framingham',
                'AUC-ROC': fram_auc,
                'Brier Score': fram_brier,
                'Calibration Slope': self._calibration_slope(true_outcomes, fram_risk)
            })
        except Exception as e:
            logger.warning(f"Could not calculate Framingham: {e}")
        
        # ASCVD
        try:
            ascvd_risk = self.ascvd.calculate_risk(df)
            ascvd_auc = roc_auc_score(true_outcomes, ascvd_risk)
            ascvd_brier = brier_score_loss(true_outcomes, ascvd_risk)
            results.append({
                'Model': 'ASCVD PCE',
                'AUC-ROC': ascvd_auc,
                'Brier Score': ascvd_brier,
                'Calibration Slope': self._calibration_slope(true_outcomes, ascvd_risk)
            })
        except Exception as e:
            logger.warning(f"Could not calculate ASCVD: {e}")
        
        return pd.DataFrame(results)
    
    def _calibration_slope(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """Calculate calibration slope using logistic regression."""
        from sklearn.linear_model import LogisticRegression
        
        # Avoid log(0) and log(1)
        y_pred = np.clip(y_pred, 1e-10, 1 - 1e-10)
        log_odds = np.log(y_pred / (1 - y_pred))
        
        model = LogisticRegression(fit_intercept=True, solver='lbfgs')
        model.fit(log_odds.reshape(-1, 1), y_true)
        
        return model.coef_[0][0]
    
    def net_reclassification_improvement(
        self,
        y_true: np.ndarray,
        risk_old: np.ndarray,
        risk_new: np.ndarray,
        thresholds: List[float] = [0.05, 0.075, 0.20]
    ) -> Dict[str, float]:
        """
        Calculate Net Reclassification Improvement (NRI).
        
        Args:
            y_true: True outcomes
            risk_old: Risk from reference model
            risk_new: Risk from new model
            thresholds: Risk category thresholds
        
        Returns:
            Dictionary with NRI metrics
        """
        def categorize(risk, thresholds):
            categories = np.zeros(len(risk))
            for i, thresh in enumerate(thresholds):
                categories[risk >= thresh] = i + 1
            return categories
        
        cat_old = categorize(risk_old, thresholds)
        cat_new = categorize(risk_new, thresholds)
        
        # Events
        events = y_true == 1
        non_events = y_true == 0
        
        # NRI for events (upward reclassification is good)
        events_up = ((cat_new > cat_old) & events).sum()
        events_down = ((cat_new < cat_old) & events).sum()
        nri_events = (events_up - events_down) / events.sum()
        
        # NRI for non-events (downward reclassification is good)
        non_events_up = ((cat_new > cat_old) & non_events).sum()
        non_events_down = ((cat_new < cat_old) & non_events).sum()
        nri_non_events = (non_events_down - non_events_up) / non_events.sum()
        
        nri = nri_events + nri_non_events
        
        return {
            'NRI': nri,
            'NRI_events': nri_events,
            'NRI_non_events': nri_non_events,
            'events_reclassified_up': events_up,
            'events_reclassified_down': events_down,
            'non_events_reclassified_up': non_events_up,
            'non_events_reclassified_down': non_events_down
        }
    
    def integrated_discrimination_improvement(
        self,
        y_true: np.ndarray,
        risk_old: np.ndarray,
        risk_new: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate Integrated Discrimination Improvement (IDI).
        
        Args:
            y_true: True outcomes
            risk_old: Risk from reference model
            risk_new: Risk from new model
        
        Returns:
            Dictionary with IDI metrics
        """
        events = y_true == 1
        non_events = y_true == 0
        
        # Discrimination slopes
        is_old = risk_old[events].mean() - risk_old[non_events].mean()
        is_new = risk_new[events].mean() - risk_new[non_events].mean()
        
        idi = is_new - is_old
        
        # Relative IDI
        relative_idi = idi / is_old if is_old > 0 else 0
        
        return {
            'IDI': idi,
            'relative_IDI': relative_idi,
            'IS_old': is_old,
            'IS_new': is_new
        }


if __name__ == "__main__":
    # Test clinical risk scores
    print("=== Clinical Risk Score Test ===")
    
    # Create test data
    np.random.seed(42)
    n = 1000
    
    test_data = pd.DataFrame({
        'age': np.random.normal(55, 10, n).clip(40, 75),
        'sex': np.random.binomial(1, 0.5, n),
        'total_cholesterol': np.random.normal(210, 40, n).clip(130, 320),
        'hdl_cholesterol': np.random.normal(50, 12, n).clip(25, 90),
        'systolic_bp': np.random.normal(130, 18, n).clip(90, 180),
        'bp_treatment': np.random.binomial(1, 0.2, n),
        'smoking': np.random.binomial(1, 0.2, n),
        'diabetes': np.random.binomial(1, 0.1, n),
        'race': np.random.choice(['white', 'black'], n, p=[0.8, 0.2]),
        'bmi': np.random.normal(27, 5, n).clip(18, 45)
    })
    
    # Calculate Framingham risk
    print("\n=== Framingham Risk Score ===")
    fram = FraminghamRiskScore()
    fram_risk = fram.calculate_risk(test_data)
    print(f"Mean 10-year risk: {fram_risk.mean():.2%}")
    print(f"Risk range: {fram_risk.min():.2%} - {fram_risk.max():.2%}")
    
    # Risk categories
    categories = [fram.get_risk_category(r) for r in fram_risk]
    print(f"Risk categories: {pd.Series(categories).value_counts().to_dict()}")
    
    # Calculate ASCVD risk
    print("\n=== ASCVD Pooled Cohort Equations ===")
    ascvd = ASCVDPooledCohort()
    ascvd_risk = ascvd.calculate_risk(test_data)
    print(f"Mean 10-year risk: {ascvd_risk.mean():.2%}")
    print(f"Risk range: {ascvd_risk.min():.2%} - {ascvd_risk.max():.2%}")
    
    # Correlation between scores
    print(f"\nCorrelation Framingham vs ASCVD: {np.corrcoef(fram_risk, ascvd_risk)[0,1]:.3f}")
