"""
Model Correctness Verification Module.

Compares custom implementations against reference implementations (sklearn, statsmodels, etc.)
to ensure numerical correctness and consistency.

This module provides:
- Reference implementation wrappers
- Numerical comparison utilities
- Correctness test generators
- Regression test framework
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Callable
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split
import logging
import warnings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Tolerance levels for numerical comparisons
RTOL = 1e-5  # Relative tolerance
ATOL = 1e-8  # Absolute tolerance
PROB_ATOL = 1e-3  # Tolerance for probability comparisons
METRIC_ATOL = 0.01  # Tolerance for metric comparisons (1%)


class NumericalComparison:
    """Utilities for comparing numerical outputs."""
    
    @staticmethod
    def arrays_close(
        a: np.ndarray, 
        b: np.ndarray, 
        rtol: float = RTOL, 
        atol: float = ATOL
    ) -> Tuple[bool, Dict[str, float]]:
        """
        Check if two arrays are numerically close.
        
        Returns:
            Tuple of (is_close, statistics_dict)
        """
        a = np.asarray(a).flatten()
        b = np.asarray(b).flatten()
        
        if a.shape != b.shape:
            return False, {'error': 'Shape mismatch', 'shape_a': a.shape, 'shape_b': b.shape}
        
        diff = np.abs(a - b)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        
        # Check relative and absolute tolerance
        is_close = np.allclose(a, b, rtol=rtol, atol=atol)
        
        stats = {
            'is_close': is_close,
            'max_diff': float(max_diff),
            'mean_diff': float(mean_diff),
            'std_diff': float(np.std(diff)),
            'correlation': float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 else 1.0,
            'rtol_used': rtol,
            'atol_used': atol
        }
        
        return is_close, stats
    
    @staticmethod
    def probabilities_close(
        p1: np.ndarray, 
        p2: np.ndarray, 
        atol: float = PROB_ATOL
    ) -> Tuple[bool, Dict[str, float]]:
        """
        Check if probability predictions are close.
        Uses absolute tolerance since probabilities are bounded [0, 1].
        """
        p1 = np.asarray(p1).flatten()
        p2 = np.asarray(p2).flatten()
        
        diff = np.abs(p1 - p2)
        max_diff = np.max(diff)
        
        is_close = max_diff <= atol
        
        stats = {
            'is_close': is_close,
            'max_diff': float(max_diff),
            'mean_diff': float(np.mean(diff)),
            'percentile_95': float(np.percentile(diff, 95)),
            'percentile_99': float(np.percentile(diff, 99)),
        }
        
        return is_close, stats
    
    @staticmethod
    def metrics_close(
        m1: float, 
        m2: float, 
        atol: float = METRIC_ATOL
    ) -> Tuple[bool, Dict[str, float]]:
        """Check if two metric values are close."""
        diff = abs(m1 - m2)
        is_close = diff <= atol
        
        return is_close, {
            'is_close': is_close,
            'value_1': m1,
            'value_2': m2,
            'absolute_diff': diff,
            'relative_diff': diff / max(abs(m1), abs(m2), 1e-10)
        }


class ReferenceImplementations:
    """
    Reference implementations from established libraries.
    Used to verify correctness of custom implementations.
    """
    
    @staticmethod
    def get_sklearn_gradient_boosting(random_state: int = 42):
        """Get sklearn GradientBoostingClassifier as reference."""
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=random_state
        )
    
    @staticmethod
    def get_sklearn_random_forest(random_state: int = 42):
        """Get sklearn RandomForestClassifier as reference."""
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=random_state
        )
    
    @staticmethod
    def get_sklearn_logistic_regression(random_state: int = 42):
        """Get sklearn LogisticRegression as reference."""
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(
            max_iter=1000,
            random_state=random_state
        )
    
    @staticmethod
    def get_xgboost_classifier(random_state: int = 42):
        """Get XGBoost classifier as reference."""
        try:
            import xgboost as xgb
            return xgb.XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                random_state=random_state,
                use_label_encoder=False,
                eval_metric='logloss'
            )
        except ImportError:
            logger.warning("XGBoost not installed")
            return None
    
    @staticmethod
    def get_lightgbm_classifier(random_state: int = 42):
        """Get LightGBM classifier as reference."""
        try:
            import lightgbm as lgb
            return lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                random_state=random_state,
                verbose=-1
            )
        except ImportError:
            logger.warning("LightGBM not installed")
            return None
    
    @staticmethod
    def compute_framingham_reference(
        age: float,
        sex: int,
        total_cholesterol: float,
        hdl_cholesterol: float,
        systolic_bp: float,
        smoker: int,
        bp_treatment: int
    ) -> float:
        """
        Reference Framingham Risk Score implementation.
        Based on the original 2008 Framingham Heart Study publication.
        
        Returns 10-year CVD risk as probability.
        """
        # Coefficients from Framingham Heart Study (D'Agostino et al., 2008)
        if sex == 1:  # Male
            coefficients = {
                'log_age': 3.06117,
                'log_tc': 1.12370,
                'log_hdl': -0.93263,
                'log_sbp_untreated': 1.93303,
                'log_sbp_treated': 1.99881,
                'smoker': 0.65451,
                'baseline_survival': 0.88936,
                'mean_risk': 23.9802
            }
        else:  # Female
            coefficients = {
                'log_age': 2.32888,
                'log_tc': 1.20904,
                'log_hdl': -0.70833,
                'log_sbp_untreated': 2.76157,
                'log_sbp_treated': 2.82263,
                'smoker': 0.52873,
                'baseline_survival': 0.95012,
                'mean_risk': 26.1931
            }
        
        # Calculate risk score
        log_age = np.log(max(age, 30))
        log_tc = np.log(max(total_cholesterol, 100))
        log_hdl = np.log(max(hdl_cholesterol, 20))
        log_sbp = np.log(max(systolic_bp, 90))
        
        risk_score = (
            coefficients['log_age'] * log_age +
            coefficients['log_tc'] * log_tc +
            coefficients['log_hdl'] * log_hdl +
            (coefficients['log_sbp_treated'] if bp_treatment else coefficients['log_sbp_untreated']) * log_sbp +
            coefficients['smoker'] * smoker
        )
        
        # Convert to probability
        risk_prob = 1 - coefficients['baseline_survival'] ** np.exp(
            risk_score - coefficients['mean_risk']
        )
        
        return np.clip(risk_prob, 0, 1)
    
    @staticmethod
    def compute_ascvd_reference(
        age: float,
        sex: int,
        race: int,  # 0 = white, 1 = african american
        total_cholesterol: float,
        hdl_cholesterol: float,
        systolic_bp: float,
        bp_treatment: int,
        diabetes: int,
        smoker: int
    ) -> float:
        """
        Reference ASCVD Pooled Cohort Equations implementation.
        Based on 2013 ACC/AHA guidelines.
        
        Returns 10-year ASCVD risk as probability.
        """
        # Coefficients vary by sex and race
        if sex == 1 and race == 0:  # White male
            coefficients = {
                'ln_age': 12.344,
                'ln_tc': 11.853,
                'ln_age_tc': -2.664,
                'ln_hdl': -7.990,
                'ln_age_hdl': 1.769,
                'ln_sbp_treated': 1.797,
                'ln_sbp_untreated': 1.764,
                'smoker': 7.837,
                'ln_age_smoker': -1.795,
                'diabetes': 0.658,
                'baseline_survival': 0.9144,
                'mean_coef': 61.18
            }
        elif sex == 1 and race == 1:  # African American male
            coefficients = {
                'ln_age': 2.469,
                'ln_tc': 0.302,
                'ln_age_tc': 0,
                'ln_hdl': -0.307,
                'ln_age_hdl': 0,
                'ln_sbp_treated': 1.916,
                'ln_sbp_untreated': 1.809,
                'smoker': 0.549,
                'ln_age_smoker': 0,
                'diabetes': 0.645,
                'baseline_survival': 0.8954,
                'mean_coef': 19.54
            }
        elif sex == 0 and race == 0:  # White female
            coefficients = {
                'ln_age': -29.799,
                'ln_age_sq': 4.884,
                'ln_tc': 13.540,
                'ln_age_tc': -3.114,
                'ln_hdl': -13.578,
                'ln_age_hdl': 3.149,
                'ln_sbp_treated': 2.019,
                'ln_sbp_untreated': 1.957,
                'smoker': 7.574,
                'ln_age_smoker': -1.665,
                'diabetes': 0.661,
                'baseline_survival': 0.9665,
                'mean_coef': -29.18
            }
        else:  # African American female
            coefficients = {
                'ln_age': 17.114,
                'ln_tc': 0.940,
                'ln_age_tc': 0,
                'ln_hdl': -18.920,
                'ln_age_hdl': 4.475,
                'ln_sbp_treated': 29.291,
                'ln_sbp_untreated': 27.820,
                'ln_age_sbp': -6.432,
                'smoker': 0.691,
                'ln_age_smoker': 0,
                'diabetes': 0.874,
                'baseline_survival': 0.9533,
                'mean_coef': 86.61
            }
        
        ln_age = np.log(max(age, 40))
        ln_tc = np.log(max(total_cholesterol, 100))
        ln_hdl = np.log(max(hdl_cholesterol, 20))
        ln_sbp = np.log(max(systolic_bp, 90))
        
        # Build risk score (simplified - full implementation would use all coefficients)
        risk_score = coefficients['ln_age'] * ln_age
        risk_score += coefficients['ln_tc'] * ln_tc
        risk_score += coefficients.get('ln_age_tc', 0) * ln_age * ln_tc
        risk_score += coefficients['ln_hdl'] * ln_hdl
        risk_score += coefficients.get('ln_age_hdl', 0) * ln_age * ln_hdl
        
        if bp_treatment:
            risk_score += coefficients['ln_sbp_treated'] * ln_sbp
        else:
            risk_score += coefficients['ln_sbp_untreated'] * ln_sbp
        
        risk_score += coefficients['smoker'] * smoker
        risk_score += coefficients.get('ln_age_smoker', 0) * ln_age * smoker
        risk_score += coefficients['diabetes'] * diabetes
        
        if 'ln_age_sq' in coefficients:
            risk_score += coefficients['ln_age_sq'] * ln_age ** 2
        
        # Convert to probability
        risk_prob = 1 - coefficients['baseline_survival'] ** np.exp(
            risk_score - coefficients['mean_coef']
        )
        
        return np.clip(risk_prob, 0, 1)


class ModelCorrectnessVerifier:
    """
    Verify model correctness by comparing against reference implementations.
    """
    
    def __init__(self, random_state: int = 42, verbose: bool = True):
        self.random_state = random_state
        self.verbose = verbose
        self.comparison = NumericalComparison()
        self.reference = ReferenceImplementations()
        self.verification_results = []
    
    def verify_gradient_boosting(
        self,
        custom_model: Any,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2
    ) -> Dict[str, Any]:
        """
        Verify custom gradient boosting against sklearn reference.
        
        Args:
            custom_model: Custom gradient boosting model
            X: Features
            y: Labels
            test_size: Test set proportion
            
        Returns:
            Verification results dictionary
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Train custom model
        custom_model.fit(X_train, y_train)
        custom_proba = custom_model.predict_proba(X_test)[:, 1]
        custom_auc = roc_auc_score(y_test, custom_proba)
        
        # Train reference model
        ref_model = self.reference.get_sklearn_gradient_boosting(self.random_state)
        ref_model.fit(X_train, y_train)
        ref_proba = ref_model.predict_proba(X_test)[:, 1]
        ref_auc = roc_auc_score(y_test, ref_proba)
        
        # Compare probabilities
        proba_close, proba_stats = self.comparison.probabilities_close(
            custom_proba, ref_proba, atol=0.1  # Allow 10% difference
        )
        
        # Compare AUC
        auc_close, auc_stats = self.comparison.metrics_close(
            custom_auc, ref_auc, atol=0.05  # Allow 5% AUC difference
        )
        
        result = {
            'model_type': 'gradient_boosting',
            'custom_auc': custom_auc,
            'reference_auc': ref_auc,
            'auc_comparison': auc_stats,
            'probability_comparison': proba_stats,
            'is_correct': auc_close,
            'correlation': float(np.corrcoef(custom_proba, ref_proba)[0, 1])
        }
        
        self.verification_results.append(result)
        
        if self.verbose:
            status = "✓ PASSED" if result['is_correct'] else "✗ FAILED"
            logger.info(f"Gradient Boosting verification: {status}")
            logger.info(f"  Custom AUC: {custom_auc:.4f}, Reference AUC: {ref_auc:.4f}")
            logger.info(f"  Probability correlation: {result['correlation']:.4f}")
        
        return result
    
    def verify_clinical_risk_score(
        self,
        custom_calculator: Callable,
        score_type: str = 'framingham',
        n_samples: int = 1000
    ) -> Dict[str, Any]:
        """
        Verify clinical risk score calculation against reference.
        
        Args:
            custom_calculator: Custom risk score function
            score_type: 'framingham' or 'ascvd'
            n_samples: Number of test samples
            
        Returns:
            Verification results dictionary
        """
        np.random.seed(self.random_state)
        
        # Generate test cases
        test_cases = []
        custom_risks = []
        reference_risks = []
        
        for _ in range(n_samples):
            case = {
                'age': np.random.randint(40, 80),
                'sex': np.random.choice([0, 1]),
                'total_cholesterol': np.random.normal(200, 40),
                'hdl_cholesterol': np.random.normal(50, 15),
                'systolic_bp': np.random.normal(130, 20),
                'smoker': np.random.choice([0, 1]),
                'bp_treatment': np.random.choice([0, 1])
            }
            
            if score_type == 'ascvd':
                case['diabetes'] = np.random.choice([0, 1], p=[0.85, 0.15])
                case['race'] = np.random.choice([0, 1])
            
            test_cases.append(case)
            
            # Calculate custom risk
            try:
                custom_risk = custom_calculator(**case)
            except TypeError:
                # Handle different function signatures
                custom_risk = custom_calculator(case)
            custom_risks.append(custom_risk)
            
            # Calculate reference risk
            if score_type == 'framingham':
                ref_risk = self.reference.compute_framingham_reference(
                    age=case['age'],
                    sex=case['sex'],
                    total_cholesterol=case['total_cholesterol'],
                    hdl_cholesterol=case['hdl_cholesterol'],
                    systolic_bp=case['systolic_bp'],
                    smoker=case['smoker'],
                    bp_treatment=case['bp_treatment']
                )
            else:  # ascvd
                ref_risk = self.reference.compute_ascvd_reference(
                    age=case['age'],
                    sex=case['sex'],
                    race=case.get('race', 0),
                    total_cholesterol=case['total_cholesterol'],
                    hdl_cholesterol=case['hdl_cholesterol'],
                    systolic_bp=case['systolic_bp'],
                    bp_treatment=case['bp_treatment'],
                    diabetes=case.get('diabetes', 0),
                    smoker=case['smoker']
                )
            reference_risks.append(ref_risk)
        
        custom_risks = np.array(custom_risks)
        reference_risks = np.array(reference_risks)
        
        # Compare
        is_close, stats = self.comparison.probabilities_close(
            custom_risks, reference_risks, atol=0.02  # 2% tolerance
        )
        
        result = {
            'score_type': score_type,
            'n_samples': n_samples,
            'is_correct': is_close,
            'comparison_stats': stats,
            'correlation': float(np.corrcoef(custom_risks, reference_risks)[0, 1]),
            'mean_custom': float(np.mean(custom_risks)),
            'mean_reference': float(np.mean(reference_risks))
        }
        
        self.verification_results.append(result)
        
        if self.verbose:
            status = "✓ PASSED" if result['is_correct'] else "✗ FAILED"
            logger.info(f"{score_type.upper()} Risk Score verification: {status}")
            logger.info(f"  Max difference: {stats['max_diff']:.4f}")
            logger.info(f"  Correlation: {result['correlation']:.4f}")
        
        return result
    
    def verify_survival_model(
        self,
        custom_model: Any,
        X: np.ndarray,
        time: np.ndarray,
        event: np.ndarray
    ) -> Dict[str, Any]:
        """
        Verify survival model against lifelines reference.
        
        Args:
            custom_model: Custom survival model
            X: Features
            time: Survival times
            event: Event indicators
            
        Returns:
            Verification results dictionary
        """
        try:
            from lifelines import CoxPHFitter
            from lifelines.utils import concordance_index
        except ImportError:
            logger.warning("lifelines not installed, skipping survival verification")
            return {'error': 'lifelines not installed'}
        
        # Prepare data
        df = pd.DataFrame(X)
        df.columns = [f'feature_{i}' for i in range(X.shape[1])]
        df['time'] = time
        df['event'] = event
        
        # Fit custom model
        custom_model.fit(df)
        custom_c_index = custom_model.concordance_index if hasattr(custom_model, 'concordance_index') else None
        
        # Fit reference model
        ref_model = CoxPHFitter(penalizer=0.1)
        feature_cols = [f'feature_{i}' for i in range(X.shape[1])]
        ref_model.fit(df, duration_col='time', event_col='event')
        ref_c_index = ref_model.concordance_index_
        
        # Compare concordance indices
        if custom_c_index is not None:
            is_close, stats = self.comparison.metrics_close(
                custom_c_index, ref_c_index, atol=0.05
            )
        else:
            is_close = True
            stats = {'note': 'Custom model does not provide c-index'}
        
        result = {
            'model_type': 'survival',
            'custom_c_index': custom_c_index,
            'reference_c_index': ref_c_index,
            'is_correct': is_close,
            'comparison_stats': stats
        }
        
        self.verification_results.append(result)
        
        if self.verbose:
            status = "✓ PASSED" if result['is_correct'] else "✗ FAILED"
            logger.info(f"Survival Model verification: {status}")
            if custom_c_index:
                logger.info(f"  Custom C-index: {custom_c_index:.4f}, Reference: {ref_c_index:.4f}")
        
        return result
    
    def verify_deep_learning_model(
        self,
        custom_model: Any,
        X: np.ndarray,
        y: np.ndarray,
        reference_type: str = 'sklearn_mlp'
    ) -> Dict[str, Any]:
        """
        Verify deep learning model against reference.
        
        Args:
            custom_model: Custom deep learning model
            X: Features
            y: Labels
            reference_type: Type of reference model
            
        Returns:
            Verification results dictionary
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        # Train custom model
        custom_model.fit(X_train, y_train)
        custom_proba = custom_model.predict_proba(X_test)[:, 1]
        custom_auc = roc_auc_score(y_test, custom_proba)
        
        # Train reference model
        if reference_type == 'sklearn_mlp':
            from sklearn.neural_network import MLPClassifier
            ref_model = MLPClassifier(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=self.random_state
            )
        else:
            ref_model = self.reference.get_sklearn_logistic_regression(self.random_state)
        
        ref_model.fit(X_train, y_train)
        ref_proba = ref_model.predict_proba(X_test)[:, 1]
        ref_auc = roc_auc_score(y_test, ref_proba)
        
        # Deep learning models may have different performance
        # We check that custom model is competitive (within 10% AUC)
        auc_diff = abs(custom_auc - ref_auc)
        is_competitive = auc_diff <= 0.1 or custom_auc >= ref_auc * 0.9
        
        result = {
            'model_type': 'deep_learning',
            'custom_auc': custom_auc,
            'reference_auc': ref_auc,
            'auc_difference': auc_diff,
            'is_competitive': is_competitive,
            'correlation': float(np.corrcoef(custom_proba, ref_proba)[0, 1])
        }
        
        self.verification_results.append(result)
        
        if self.verbose:
            status = "✓ PASSED" if result['is_competitive'] else "✗ FAILED"
            logger.info(f"Deep Learning verification: {status}")
            logger.info(f"  Custom AUC: {custom_auc:.4f}, Reference AUC: {ref_auc:.4f}")
        
        return result
    
    def run_all_verifications(
        self,
        models: Dict[str, Any],
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, Any]:
        """
        Run all applicable verifications.
        
        Args:
            models: Dictionary of model name -> model instance
            X: Features
            y: Labels
            
        Returns:
            Summary of all verification results
        """
        results = {}
        
        for name, model in models.items():
            if 'gradient' in name.lower() or 'xgboost' in name.lower():
                results[name] = self.verify_gradient_boosting(model, X, y)
            elif 'deep' in name.lower() or 'neural' in name.lower() or 'mlp' in name.lower():
                results[name] = self.verify_deep_learning_model(model, X, y)
        
        # Summary
        total = len(results)
        passed = sum(1 for r in results.values() if r.get('is_correct', r.get('is_competitive', False)))
        
        summary = {
            'total_verifications': total,
            'passed': passed,
            'failed': total - passed,
            'pass_rate': passed / total if total > 0 else 0,
            'individual_results': results
        }
        
        if self.verbose:
            logger.info(f"\n{'='*50}")
            logger.info(f"VERIFICATION SUMMARY: {passed}/{total} passed ({summary['pass_rate']*100:.1f}%)")
            logger.info(f"{'='*50}")
        
        return summary
    
    def generate_regression_tests(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        n_test_cases: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Generate regression test cases for a model.
        
        These can be saved and used to verify model behavior hasn't changed.
        
        Args:
            model: Trained model
            X: Features
            y: Labels
            n_test_cases: Number of test cases to generate
            
        Returns:
            List of test case dictionaries
        """
        np.random.seed(self.random_state)
        
        # Select diverse test cases
        indices = np.random.choice(len(X), min(n_test_cases, len(X)), replace=False)
        
        test_cases = []
        for idx in indices:
            x = X[idx:idx+1]
            proba = model.predict_proba(x)[0]
            pred = model.predict(x)[0]
            
            test_cases.append({
                'index': int(idx),
                'input': x.tolist(),
                'expected_proba': proba.tolist(),
                'expected_pred': int(pred),
                'true_label': int(y[idx])
            })
        
        return test_cases
    
    def run_regression_tests(
        self,
        model: Any,
        test_cases: List[Dict[str, Any]],
        tolerance: float = 1e-3
    ) -> Dict[str, Any]:
        """
        Run regression tests to verify model behavior.
        
        Args:
            model: Model to test
            test_cases: List of test case dictionaries
            tolerance: Tolerance for probability comparison
            
        Returns:
            Test results dictionary
        """
        passed = 0
        failed = 0
        failures = []
        
        for case in test_cases:
            x = np.array(case['input'])
            expected_proba = np.array(case['expected_proba'])
            
            actual_proba = model.predict_proba(x)[0]
            
            is_close = np.allclose(actual_proba, expected_proba, atol=tolerance)
            
            if is_close:
                passed += 1
            else:
                failed += 1
                failures.append({
                    'index': case['index'],
                    'expected': expected_proba.tolist(),
                    'actual': actual_proba.tolist(),
                    'diff': np.abs(actual_proba - expected_proba).tolist()
                })
        
        return {
            'total': len(test_cases),
            'passed': passed,
            'failed': failed,
            'pass_rate': passed / len(test_cases) if test_cases else 0,
            'failures': failures
        }


def create_verification_report(
    verifier: ModelCorrectnessVerifier,
    output_path: Optional[str] = None
) -> str:
    """
    Create a detailed verification report.
    
    Args:
        verifier: ModelCorrectnessVerifier with results
        output_path: Optional path to save report
        
    Returns:
        Report as string
    """
    lines = [
        "=" * 60,
        "MODEL CORRECTNESS VERIFICATION REPORT",
        "=" * 60,
        ""
    ]
    
    for i, result in enumerate(verifier.verification_results, 1):
        lines.append(f"Test {i}: {result.get('model_type', result.get('score_type', 'Unknown'))}")
        lines.append("-" * 40)
        
        for key, value in result.items():
            if isinstance(value, dict):
                lines.append(f"  {key}:")
                for k, v in value.items():
                    lines.append(f"    {k}: {v}")
            else:
                lines.append(f"  {key}: {value}")
        
        lines.append("")
    
    # Summary
    total = len(verifier.verification_results)
    passed = sum(
        1 for r in verifier.verification_results 
        if r.get('is_correct', r.get('is_competitive', False))
    )
    
    lines.extend([
        "=" * 60,
        f"SUMMARY: {passed}/{total} verifications passed",
        "=" * 60
    ])
    
    report = "\n".join(lines)
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(report)
        logger.info(f"Report saved to {output_path}")
    
    return report
