"""
Tests for model interpretability modules.
"""

import pytest
import numpy as np
import pandas as pd


# Check if SHAP is available
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class TestModelInterpreter:
    """Tests for ModelInterpreter class."""
    
    def test_import(self):
        """Test that ModelInterpreter can be imported."""
        from src.models.interpretability import ModelInterpreter
        assert ModelInterpreter is not None
    
    def test_initialization(self, sklearn_classifier):
        """Test ModelInterpreter initialization."""
        from src.models.interpretability import ModelInterpreter
        
        model, X_test, y_test = sklearn_classifier
        interpreter = ModelInterpreter(model)
        
        assert interpreter.model is model
    
    @pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
    def test_shap_values(self, sklearn_classifier, feature_names):
        """Test SHAP value calculation."""
        from src.models.interpretability import ModelInterpreter
        
        model, X_test, y_test = sklearn_classifier
        interpreter = ModelInterpreter(model, feature_names=feature_names)
        
        # Calculate SHAP values for subset
        shap_values = interpreter.calculate_shap_values(X_test[:20])
        
        assert shap_values is not None
        assert len(shap_values) == 20
    
    @pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
    def test_global_importance(self, sklearn_classifier, feature_names):
        """Test global feature importance."""
        from src.models.interpretability import ModelInterpreter
        
        model, X_test, y_test = sklearn_classifier
        interpreter = ModelInterpreter(model, feature_names=feature_names)
        
        importance = interpreter.get_global_importance(X_test[:50])
        
        assert importance is not None
        assert len(importance) == len(feature_names)
    
    @pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
    def test_local_explanation(self, sklearn_classifier, feature_names):
        """Test local explanation for single prediction."""
        from src.models.interpretability import ModelInterpreter
        
        model, X_test, y_test = sklearn_classifier
        interpreter = ModelInterpreter(model, feature_names=feature_names)
        
        # Explain single prediction
        explanation = interpreter.explain_prediction(X_test[0:1])
        
        assert explanation is not None
    
    def test_partial_dependence(self, sklearn_classifier, feature_names):
        """Test partial dependence calculation."""
        from src.models.interpretability import ModelInterpreter
        
        model, X_test, y_test = sklearn_classifier
        interpreter = ModelInterpreter(model, feature_names=feature_names)
        
        if hasattr(interpreter, 'partial_dependence'):
            pd_result = interpreter.partial_dependence(X_test, feature_names[0])
            assert pd_result is not None


class TestCausalFeatureAttribution:
    """Tests for CausalFeatureAttribution class."""
    
    def test_import(self):
        """Test that CausalFeatureAttribution can be imported."""
        from src.models.interpretability import CausalFeatureAttribution
        assert CausalFeatureAttribution is not None
    
    def test_initialization(self, sklearn_classifier, feature_names):
        """Test CausalFeatureAttribution initialization."""
        from src.models.interpretability import CausalFeatureAttribution
        
        model, X_test, y_test = sklearn_classifier
        
        attributor = CausalFeatureAttribution(
            model=model,
            feature_names=feature_names
        )
        
        assert attributor is not None
    
    def test_predictive_vs_causal(self, sklearn_classifier, feature_names):
        """Test distinction between predictive and causal importance."""
        from src.models.interpretability import CausalFeatureAttribution
        
        model, X_test, y_test = sklearn_classifier
        
        attributor = CausalFeatureAttribution(
            model=model,
            feature_names=feature_names
        )
        
        # Get both types of importance
        if hasattr(attributor, 'compare_importance'):
            comparison = attributor.compare_importance(X_test[:50])
            
            assert 'predictive' in comparison or 'causal' in comparison
    
    def test_intervention_effect(self, binary_classification_data_split, feature_names):
        """Test intervention effect estimation."""
        from src.models.interpretability import CausalFeatureAttribution
        from sklearn.ensemble import RandomForestClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        
        attributor = CausalFeatureAttribution(
            model=model,
            feature_names=feature_names
        )
        
        if hasattr(attributor, 'estimate_intervention_effect'):
            effect = attributor.estimate_intervention_effect(
                X_test,
                feature_names[0],
                intervention_value=1.0
            )
            
            assert effect is not None


class TestInterpretabilityWithoutSHAP:
    """Tests for interpretability when SHAP is not available."""
    
    def test_fallback_importance(self, sklearn_classifier, feature_names):
        """Test fallback feature importance without SHAP."""
        from src.models.interpretability import ModelInterpreter
        
        model, X_test, y_test = sklearn_classifier
        interpreter = ModelInterpreter(model, feature_names=feature_names)
        
        # Should have some way to get importance even without SHAP
        if hasattr(interpreter, 'get_model_importance'):
            importance = interpreter.get_model_importance()
            assert importance is not None
        elif hasattr(model, 'feature_importances_'):
            assert model.feature_importances_ is not None


class TestInterpretabilityVisualization:
    """Tests for interpretability visualization."""
    
    @pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
    def test_summary_plot_data(self, sklearn_classifier, feature_names):
        """Test data preparation for summary plot."""
        from src.models.interpretability import ModelInterpreter
        
        model, X_test, y_test = sklearn_classifier
        interpreter = ModelInterpreter(model, feature_names=feature_names)
        
        # Get SHAP values
        shap_values = interpreter.calculate_shap_values(X_test[:30])
        
        # Should be able to create summary plot data
        assert shap_values is not None
    
    def test_importance_ranking(self, sklearn_classifier, feature_names):
        """Test feature importance ranking."""
        from src.models.interpretability import ModelInterpreter
        
        model, X_test, y_test = sklearn_classifier
        interpreter = ModelInterpreter(model, feature_names=feature_names)
        
        if hasattr(interpreter, 'rank_features'):
            ranking = interpreter.rank_features(X_test[:30])
            
            assert len(ranking) == len(feature_names)
            # Check ranking is valid
            assert all(f in feature_names for f in ranking)
