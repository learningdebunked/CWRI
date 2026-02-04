"""
Tests for counterfactual and causal inference modules.
"""

import pytest
import numpy as np
import pandas as pd


class TestCausalDAG:
    """Tests for CausalDAG class."""
    
    def test_import(self):
        """Test that CausalDAG can be imported."""
        from src.counterfactual.structural_causal_model import CausalDAG
        assert CausalDAG is not None
    
    def test_initialization(self):
        """Test CausalDAG initialization."""
        from src.counterfactual.structural_causal_model import CausalDAG
        
        dag = CausalDAG()
        assert dag is not None
        assert len(dag.nodes) == 0
    
    def test_add_node(self):
        """Test adding nodes to DAG."""
        from src.counterfactual.structural_causal_model import CausalDAG, NodeType
        
        dag = CausalDAG()
        dag.add_node("age", NodeType.CONFOUNDER)
        dag.add_node("smoking", NodeType.TREATMENT)
        dag.add_node("cvd", NodeType.OUTCOME)
        
        assert len(dag.nodes) == 3
        assert "age" in dag.nodes
        assert "smoking" in dag.nodes
        assert "cvd" in dag.nodes
    
    def test_add_edge(self):
        """Test adding edges to DAG."""
        from src.counterfactual.structural_causal_model import CausalDAG, NodeType
        
        dag = CausalDAG()
        dag.add_node("age", NodeType.CONFOUNDER)
        dag.add_node("smoking", NodeType.TREATMENT)
        dag.add_node("cvd", NodeType.OUTCOME)
        
        dag.add_edge("age", "smoking")
        dag.add_edge("age", "cvd")
        dag.add_edge("smoking", "cvd")
        
        assert len(dag.edges) == 3
    
    def test_topological_sort(self):
        """Test topological sorting."""
        from src.counterfactual.structural_causal_model import CausalDAG, NodeType
        
        dag = CausalDAG()
        dag.add_node("age", NodeType.CONFOUNDER)
        dag.add_node("smoking", NodeType.TREATMENT)
        dag.add_node("cvd", NodeType.OUTCOME)
        
        dag.add_edge("age", "smoking")
        dag.add_edge("age", "cvd")
        dag.add_edge("smoking", "cvd")
        
        order = dag.topological_sort()
        
        # Age should come before smoking and cvd
        assert order.index("age") < order.index("smoking")
        assert order.index("age") < order.index("cvd")
        assert order.index("smoking") < order.index("cvd")
    
    def test_get_parents(self):
        """Test getting parent nodes."""
        from src.counterfactual.structural_causal_model import CausalDAG, NodeType
        
        dag = CausalDAG()
        dag.add_node("age", NodeType.CONFOUNDER)
        dag.add_node("smoking", NodeType.TREATMENT)
        dag.add_node("cvd", NodeType.OUTCOME)
        
        dag.add_edge("age", "smoking")
        dag.add_edge("age", "cvd")
        dag.add_edge("smoking", "cvd")
        
        cvd_parents = dag.get_parents("cvd")
        
        assert "age" in cvd_parents
        assert "smoking" in cvd_parents
    
    def test_get_children(self):
        """Test getting child nodes."""
        from src.counterfactual.structural_causal_model import CausalDAG, NodeType
        
        dag = CausalDAG()
        dag.add_node("age", NodeType.CONFOUNDER)
        dag.add_node("smoking", NodeType.TREATMENT)
        dag.add_node("cvd", NodeType.OUTCOME)
        
        dag.add_edge("age", "smoking")
        dag.add_edge("age", "cvd")
        
        age_children = dag.get_children("age")
        
        assert "smoking" in age_children
        assert "cvd" in age_children
    
    def test_adjustment_set(self):
        """Test minimal adjustment set identification."""
        from src.counterfactual.structural_causal_model import CausalDAG, NodeType
        
        dag = CausalDAG()
        dag.add_node("age", NodeType.CONFOUNDER)
        dag.add_node("smoking", NodeType.TREATMENT)
        dag.add_node("cvd", NodeType.OUTCOME)
        
        dag.add_edge("age", "smoking")
        dag.add_edge("age", "cvd")
        dag.add_edge("smoking", "cvd")
        
        adjustment = dag.get_minimal_adjustment_set("smoking", "cvd")
        
        # Age is a confounder and should be in adjustment set
        assert "age" in adjustment


class TestStructuralCausalModel:
    """Tests for StructuralCausalModel class."""
    
    def test_import(self):
        """Test that StructuralCausalModel can be imported."""
        from src.counterfactual.structural_causal_model import StructuralCausalModel
        assert StructuralCausalModel is not None
    
    def test_initialization(self):
        """Test SCM initialization."""
        from src.counterfactual.structural_causal_model import (
            CausalDAG, StructuralCausalModel, NodeType
        )
        
        dag = CausalDAG()
        dag.add_node("X", NodeType.TREATMENT)
        dag.add_node("Y", NodeType.OUTCOME)
        dag.add_edge("X", "Y")
        
        scm = StructuralCausalModel(dag)
        assert scm.dag is dag
    
    def test_fit(self):
        """Test SCM fitting."""
        from src.counterfactual.structural_causal_model import (
            CausalDAG, StructuralCausalModel, NodeType
        )
        
        # Create simple DAG
        dag = CausalDAG()
        dag.add_node("X", NodeType.TREATMENT)
        dag.add_node("Y", NodeType.OUTCOME)
        dag.add_edge("X", "Y")
        
        scm = StructuralCausalModel(dag)
        
        # Create data
        np.random.seed(42)
        n = 500
        X = np.random.randn(n)
        Y = 2 * X + np.random.randn(n) * 0.5
        
        data = pd.DataFrame({'X': X, 'Y': Y})
        scm.fit(data)
        
        # Should have learned structural equations
        assert scm.equations is not None or hasattr(scm, 'fitted')
    
    def test_do_intervention(self):
        """Test do-intervention."""
        from src.counterfactual.structural_causal_model import (
            CausalDAG, StructuralCausalModel, NodeType
        )
        
        dag = CausalDAG()
        dag.add_node("X", NodeType.TREATMENT)
        dag.add_node("Y", NodeType.OUTCOME)
        dag.add_edge("X", "Y")
        
        scm = StructuralCausalModel(dag)
        
        np.random.seed(42)
        n = 500
        X = np.random.randn(n)
        Y = 2 * X + np.random.randn(n) * 0.5
        
        data = pd.DataFrame({'X': X, 'Y': Y})
        scm.fit(data)
        
        # Apply do(X=1)
        intervened = scm.do("X", 1.0)
        
        assert intervened is not None
    
    def test_compute_ate(self):
        """Test Average Treatment Effect computation."""
        from src.counterfactual.structural_causal_model import (
            CausalDAG, StructuralCausalModel, NodeType
        )
        
        dag = CausalDAG()
        dag.add_node("X", NodeType.TREATMENT)
        dag.add_node("Y", NodeType.OUTCOME)
        dag.add_edge("X", "Y")
        
        scm = StructuralCausalModel(dag)
        
        np.random.seed(42)
        n = 1000
        X = np.random.randn(n)
        Y = 2 * X + np.random.randn(n) * 0.5  # True effect is 2
        
        data = pd.DataFrame({'X': X, 'Y': Y})
        scm.fit(data)
        
        ate_result = scm.compute_ate("X", "Y", (0, 1))
        
        assert 'ate' in ate_result
        # ATE should be close to 2 (the true effect)
        assert abs(ate_result['ate'] - 2.0) < 1.0


class TestCreateCVDCausalDAG:
    """Tests for CVD-specific causal DAG."""
    
    def test_import(self):
        """Test that create_cvd_causal_dag can be imported."""
        from src.counterfactual.structural_causal_model import create_cvd_causal_dag
        assert create_cvd_causal_dag is not None
    
    def test_create_dag(self):
        """Test CVD DAG creation."""
        from src.counterfactual.structural_causal_model import create_cvd_causal_dag
        
        dag = create_cvd_causal_dag()
        
        assert dag is not None
        assert len(dag.nodes) > 0
        assert len(dag.edges) > 0
    
    def test_dag_has_expected_nodes(self):
        """Test that CVD DAG has expected nodes."""
        from src.counterfactual.structural_causal_model import create_cvd_causal_dag
        
        dag = create_cvd_causal_dag()
        
        # Should have key CVD-related nodes
        expected_nodes = ['age', 'cvd_outcome']
        for node in expected_nodes:
            assert node in dag.nodes, f"Missing expected node: {node}"


class TestCausalModel:
    """Tests for CausalModel class."""
    
    def test_import(self):
        """Test that CausalModel can be imported."""
        from src.counterfactual.causal_model import CausalModel
        assert CausalModel is not None
    
    def test_initialization(self):
        """Test CausalModel initialization."""
        from src.counterfactual.causal_model import CausalModel
        
        model = CausalModel()
        assert model is not None
    
    def test_estimate_ate(self, binary_classification_data):
        """Test ATE estimation."""
        from src.counterfactual.causal_model import CausalModel
        
        X, y = binary_classification_data
        
        # Create treatment variable
        treatment = (X[:, 0] > 0).astype(int)
        
        model = CausalModel()
        model.fit(X, treatment, y)
        
        ate = model.estimate_ate()
        
        assert ate is not None
        assert isinstance(ate, (float, dict))


class TestBehavioralIntervention:
    """Tests for BehavioralIntervention class."""
    
    def test_import(self):
        """Test that BehavioralIntervention can be imported."""
        from src.counterfactual.interventions import BehavioralIntervention
        assert BehavioralIntervention is not None
    
    def test_initialization(self):
        """Test intervention initialization."""
        from src.counterfactual.interventions import BehavioralIntervention
        
        intervention = BehavioralIntervention(
            name="increase_activity",
            target_feature="steps",
            effect_size=0.2,
            description="Increase daily steps"
        )
        
        assert intervention.name == "increase_activity"
        assert intervention.target_feature == "steps"
        assert intervention.effect_size == 0.2
    
    def test_apply_intervention(self):
        """Test applying intervention to data."""
        from src.counterfactual.interventions import BehavioralIntervention
        
        intervention = BehavioralIntervention(
            name="increase_activity",
            target_feature="steps",
            effect_size=1000,  # Add 1000 steps
            effect_type="additive"
        )
        
        # Create test data
        data = pd.DataFrame({
            'user_id': [1, 2, 3],
            'steps': [5000, 6000, 7000]
        })
        
        modified = intervention.apply(data)
        
        # Steps should increase
        assert (modified['steps'] > data['steps']).all()


class TestInterventionLibrary:
    """Tests for InterventionLibrary."""
    
    def test_import(self):
        """Test that InterventionLibrary can be imported."""
        from src.counterfactual.interventions import InterventionLibrary
        assert InterventionLibrary is not None
    
    def test_get_interventions(self):
        """Test getting available interventions."""
        from src.counterfactual.interventions import InterventionLibrary
        
        library = InterventionLibrary()
        interventions = library.get_all_interventions()
        
        assert isinstance(interventions, (list, dict))
        assert len(interventions) > 0
    
    def test_get_intervention_by_name(self):
        """Test getting intervention by name."""
        from src.counterfactual.interventions import InterventionLibrary
        
        library = InterventionLibrary()
        
        # Get first available intervention
        all_interventions = library.get_all_interventions()
        if isinstance(all_interventions, dict):
            name = list(all_interventions.keys())[0]
        else:
            name = all_interventions[0].name
        
        intervention = library.get_intervention(name)
        assert intervention is not None


class TestCounterfactualSimulator:
    """Tests for CounterfactualSimulator."""
    
    def test_import(self):
        """Test that CounterfactualSimulator can be imported."""
        from src.counterfactual.simulator import CounterfactualSimulator
        assert CounterfactualSimulator is not None
    
    def test_initialization(self):
        """Test simulator initialization."""
        from src.counterfactual.simulator import CounterfactualSimulator
        from sklearn.ensemble import RandomForestClassifier
        
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        simulator = CounterfactualSimulator(model)
        
        assert simulator.model is model
    
    def test_simulate_intervention(self, binary_classification_data_split, feature_names):
        """Test intervention simulation."""
        from src.counterfactual.simulator import CounterfactualSimulator
        from src.counterfactual.interventions import BehavioralIntervention
        from sklearn.ensemble import RandomForestClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        # Train model
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        
        simulator = CounterfactualSimulator(model, feature_names=feature_names)
        
        # Create intervention
        intervention = BehavioralIntervention(
            name="test",
            target_feature=feature_names[0],
            effect_size=1.0,
            effect_type="additive"
        )
        
        # Simulate
        results = simulator.simulate(X_test, intervention)
        
        assert results is not None
        assert 'baseline_risk' in results or 'original_predictions' in results
    
    def test_dose_response(self, binary_classification_data_split, feature_names):
        """Test dose-response analysis."""
        from src.counterfactual.simulator import CounterfactualSimulator
        from sklearn.ensemble import RandomForestClassifier
        
        X_train, X_test, y_train, y_test = binary_classification_data_split
        
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        
        simulator = CounterfactualSimulator(model, feature_names=feature_names)
        
        # Test dose-response if method exists
        if hasattr(simulator, 'dose_response_analysis'):
            results = simulator.dose_response_analysis(
                X_test,
                feature_names[0],
                doses=[0.5, 1.0, 1.5, 2.0]
            )
            
            assert results is not None


class TestCausalForest:
    """Tests for CausalForest."""
    
    def test_import(self):
        """Test that CausalForest can be imported."""
        from src.counterfactual.causal_model import CausalForest
        assert CausalForest is not None
    
    def test_initialization(self):
        """Test CausalForest initialization."""
        from src.counterfactual.causal_model import CausalForest
        
        forest = CausalForest(n_estimators=10)
        assert forest.n_estimators == 10
    
    def test_fit_predict(self, binary_classification_data):
        """Test CausalForest fit and predict."""
        from src.counterfactual.causal_model import CausalForest
        
        X, y = binary_classification_data
        treatment = (X[:, 0] > 0).astype(int)
        
        forest = CausalForest(n_estimators=10)
        forest.fit(X, treatment, y)
        
        # Predict treatment effects
        effects = forest.predict(X[:10])
        
        assert len(effects) == 10


class TestCausalInferenceValidation:
    """Validation tests for causal inference."""
    
    def test_ate_sign(self):
        """Test that ATE has correct sign for known effect."""
        from src.counterfactual.causal_model import CausalModel
        
        np.random.seed(42)
        n = 1000
        
        # Create data with known positive treatment effect
        X = np.random.randn(n, 5)
        treatment = (X[:, 0] > 0).astype(int)
        # Outcome increases with treatment
        y = 0.5 * treatment + 0.3 * X[:, 1] + np.random.randn(n) * 0.1
        y = (y > 0.5).astype(int)
        
        model = CausalModel()
        model.fit(X, treatment, y)
        
        ate = model.estimate_ate()
        
        # ATE should be positive
        if isinstance(ate, dict):
            ate_value = ate.get('ate', ate.get('effect', 0))
        else:
            ate_value = ate
        
        assert ate_value > 0
    
    def test_no_effect_scenario(self):
        """Test ATE is near zero when no treatment effect."""
        from src.counterfactual.causal_model import CausalModel
        
        np.random.seed(42)
        n = 1000
        
        # Create data with no treatment effect
        X = np.random.randn(n, 5)
        treatment = np.random.randint(0, 2, n)
        # Outcome independent of treatment
        y = (0.3 * X[:, 1] + np.random.randn(n) * 0.5 > 0).astype(int)
        
        model = CausalModel()
        model.fit(X, treatment, y)
        
        ate = model.estimate_ate()
        
        if isinstance(ate, dict):
            ate_value = ate.get('ate', ate.get('effect', 0))
        else:
            ate_value = ate
        
        # ATE should be close to zero
        assert abs(ate_value) < 0.3
