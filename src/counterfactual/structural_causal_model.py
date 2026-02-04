"""
Structural Causal Model (SCM) for CVD Risk Analysis.
Implements formal causal DAG with interventional and counterfactual inference.
Based on Pearl's causal hierarchy and do-calculus.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NodeType(Enum):
    """Types of nodes in the causal DAG."""
    EXPOSURE = "exposure"  # Treatment/intervention variables
    OUTCOME = "outcome"    # CVD outcome
    CONFOUNDER = "confounder"  # Common causes
    MEDIATOR = "mediator"  # On causal pathway
    COLLIDER = "collider"  # Common effect
    INSTRUMENTAL = "instrumental"  # Instrument for causal identification


@dataclass
class CausalNode:
    """Node in the causal DAG."""
    name: str
    node_type: NodeType
    parents: List[str]
    description: str = ""
    is_observed: bool = True


class CausalDAG:
    """
    Directed Acyclic Graph for causal inference.
    Implements the causal structure for CVD risk prediction.
    """
    
    def __init__(self):
        """Initialize empty DAG."""
        self.nodes: Dict[str, CausalNode] = {}
        self.edges: List[Tuple[str, str]] = []
        self._adjacency: Dict[str, Set[str]] = {}
        self._reverse_adjacency: Dict[str, Set[str]] = {}
    
    def add_node(self, node: CausalNode):
        """Add a node to the DAG."""
        self.nodes[node.name] = node
        if node.name not in self._adjacency:
            self._adjacency[node.name] = set()
        if node.name not in self._reverse_adjacency:
            self._reverse_adjacency[node.name] = set()
        
        # Add edges from parents
        for parent in node.parents:
            self.add_edge(parent, node.name)
    
    def add_edge(self, parent: str, child: str):
        """Add directed edge from parent to child."""
        self.edges.append((parent, child))
        
        if parent not in self._adjacency:
            self._adjacency[parent] = set()
        self._adjacency[parent].add(child)
        
        if child not in self._reverse_adjacency:
            self._reverse_adjacency[child] = set()
        self._reverse_adjacency[child].add(parent)
    
    def get_parents(self, node: str) -> Set[str]:
        """Get parents of a node."""
        return self._reverse_adjacency.get(node, set())
    
    def get_children(self, node: str) -> Set[str]:
        """Get children of a node."""
        return self._adjacency.get(node, set())
    
    def get_ancestors(self, node: str) -> Set[str]:
        """Get all ancestors of a node."""
        ancestors = set()
        to_visit = list(self.get_parents(node))
        
        while to_visit:
            current = to_visit.pop()
            if current not in ancestors:
                ancestors.add(current)
                to_visit.extend(self.get_parents(current))
        
        return ancestors
    
    def get_descendants(self, node: str) -> Set[str]:
        """Get all descendants of a node."""
        descendants = set()
        to_visit = list(self.get_children(node))
        
        while to_visit:
            current = to_visit.pop()
            if current not in descendants:
                descendants.add(current)
                to_visit.extend(self.get_children(current))
        
        return descendants
    
    def is_d_separated(
        self,
        x: str,
        y: str,
        conditioning_set: Set[str]
    ) -> bool:
        """
        Check if X and Y are d-separated given conditioning set.
        Uses the Bayes-Ball algorithm.
        """
        # Simplified d-separation check
        # Full implementation would use Bayes-Ball algorithm
        
        # If there's a direct path and no conditioning, not d-separated
        if y in self.get_children(x) or x in self.get_children(y):
            if not conditioning_set:
                return False
        
        return True
    
    def get_backdoor_paths(self, treatment: str, outcome: str) -> List[List[str]]:
        """Find all backdoor paths from treatment to outcome."""
        backdoor_paths = []
        
        # Get parents of treatment (potential backdoor path starts)
        treatment_parents = self.get_parents(treatment)
        
        for parent in treatment_parents:
            # Find paths from parent to outcome
            paths = self._find_paths(parent, outcome, visited={treatment})
            for path in paths:
                backdoor_paths.append([treatment, parent] + path)
        
        return backdoor_paths
    
    def _find_paths(
        self,
        start: str,
        end: str,
        visited: Set[str] = None
    ) -> List[List[str]]:
        """Find all paths between two nodes."""
        if visited is None:
            visited = set()
        
        if start == end:
            return [[end]]
        
        if start in visited:
            return []
        
        visited = visited | {start}
        paths = []
        
        # Check children and parents (undirected for path finding)
        neighbors = self.get_children(start) | self.get_parents(start)
        
        for neighbor in neighbors:
            if neighbor not in visited:
                sub_paths = self._find_paths(neighbor, end, visited)
                for path in sub_paths:
                    paths.append([start] + path)
        
        return paths
    
    def get_minimal_adjustment_set(
        self,
        treatment: str,
        outcome: str
    ) -> Set[str]:
        """
        Find minimal sufficient adjustment set for causal effect identification.
        Uses backdoor criterion.
        """
        # Get all backdoor paths
        backdoor_paths = self.get_backdoor_paths(treatment, outcome)
        
        if not backdoor_paths:
            return set()
        
        # Find variables that block all backdoor paths
        # Simple approach: use parents of treatment that are not descendants of treatment
        treatment_parents = self.get_parents(treatment)
        treatment_descendants = self.get_descendants(treatment)
        
        adjustment_set = treatment_parents - treatment_descendants
        
        return adjustment_set
    
    def get_frontdoor_variables(
        self,
        treatment: str,
        outcome: str
    ) -> Set[str]:
        """Find variables satisfying frontdoor criterion."""
        # Mediators between treatment and outcome
        treatment_children = self.get_children(treatment)
        outcome_parents = self.get_parents(outcome)
        
        # Variables that are children of treatment and parents of outcome
        frontdoor_candidates = treatment_children & outcome_parents
        
        return frontdoor_candidates
    
    def validate_dag(self) -> Tuple[bool, List[str]]:
        """Validate DAG structure (check for cycles)."""
        errors = []
        
        # Check for cycles using DFS
        visited = set()
        rec_stack = set()
        
        def has_cycle(node: str) -> bool:
            visited.add(node)
            rec_stack.add(node)
            
            for child in self.get_children(node):
                if child not in visited:
                    if has_cycle(child):
                        return True
                elif child in rec_stack:
                    return True
            
            rec_stack.remove(node)
            return False
        
        for node in self.nodes:
            if node not in visited:
                if has_cycle(node):
                    errors.append(f"Cycle detected involving node: {node}")
        
        return len(errors) == 0, errors
    
    def to_dict(self) -> Dict:
        """Convert DAG to dictionary representation."""
        return {
            'nodes': {
                name: {
                    'type': node.node_type.value,
                    'parents': node.parents,
                    'description': node.description,
                    'is_observed': node.is_observed
                }
                for name, node in self.nodes.items()
            },
            'edges': self.edges
        }


def create_cvd_causal_dag() -> CausalDAG:
    """
    Create the causal DAG for CVD risk prediction.
    Based on epidemiological knowledge and the paper's framework.
    
    Structure:
    - Demographics (age, sex) -> All other variables
    - Socioeconomic factors -> Behavioral factors
    - Behavioral factors (diet, activity, smoking) -> Biomarkers
    - Biomarkers -> CVD outcome
    - Retail transactions -> Diet quality (proxy)
    - Wearable metrics -> Physical activity (proxy)
    """
    dag = CausalDAG()
    
    # ===== CONFOUNDERS (Demographics & Socioeconomic) =====
    dag.add_node(CausalNode(
        name="age",
        node_type=NodeType.CONFOUNDER,
        parents=[],
        description="Age in years"
    ))
    
    dag.add_node(CausalNode(
        name="sex",
        node_type=NodeType.CONFOUNDER,
        parents=[],
        description="Biological sex"
    ))
    
    dag.add_node(CausalNode(
        name="socioeconomic_status",
        node_type=NodeType.CONFOUNDER,
        parents=["age"],
        description="Income, education level"
    ))
    
    dag.add_node(CausalNode(
        name="family_history",
        node_type=NodeType.CONFOUNDER,
        parents=[],
        description="Family history of CVD"
    ))
    
    dag.add_node(CausalNode(
        name="genetics",
        node_type=NodeType.CONFOUNDER,
        parents=["family_history"],
        description="Genetic predisposition (unobserved)",
        is_observed=False
    ))
    
    # ===== EXPOSURES (Behavioral Factors) =====
    dag.add_node(CausalNode(
        name="diet_quality",
        node_type=NodeType.EXPOSURE,
        parents=["age", "sex", "socioeconomic_status"],
        description="Overall diet quality score"
    ))
    
    dag.add_node(CausalNode(
        name="physical_activity",
        node_type=NodeType.EXPOSURE,
        parents=["age", "sex", "socioeconomic_status"],
        description="Physical activity level"
    ))
    
    dag.add_node(CausalNode(
        name="smoking_status",
        node_type=NodeType.EXPOSURE,
        parents=["age", "socioeconomic_status"],
        description="Current smoking status"
    ))
    
    dag.add_node(CausalNode(
        name="alcohol_consumption",
        node_type=NodeType.EXPOSURE,
        parents=["age", "sex", "socioeconomic_status"],
        description="Alcohol consumption level"
    ))
    
    dag.add_node(CausalNode(
        name="sleep_quality",
        node_type=NodeType.EXPOSURE,
        parents=["age", "physical_activity"],
        description="Sleep duration and quality"
    ))
    
    dag.add_node(CausalNode(
        name="stress_level",
        node_type=NodeType.EXPOSURE,
        parents=["socioeconomic_status", "sleep_quality"],
        description="Chronic stress level"
    ))
    
    # ===== MEDIATORS (Biomarkers) =====
    dag.add_node(CausalNode(
        name="bmi",
        node_type=NodeType.MEDIATOR,
        parents=["diet_quality", "physical_activity", "age", "sex", "genetics"],
        description="Body Mass Index"
    ))
    
    dag.add_node(CausalNode(
        name="blood_pressure",
        node_type=NodeType.MEDIATOR,
        parents=["diet_quality", "physical_activity", "stress_level", "age", "sex", 
                 "smoking_status", "alcohol_consumption", "bmi", "genetics"],
        description="Systolic blood pressure"
    ))
    
    dag.add_node(CausalNode(
        name="cholesterol",
        node_type=NodeType.MEDIATOR,
        parents=["diet_quality", "physical_activity", "age", "sex", "bmi", "genetics"],
        description="Total cholesterol / LDL"
    ))
    
    dag.add_node(CausalNode(
        name="glucose",
        node_type=NodeType.MEDIATOR,
        parents=["diet_quality", "physical_activity", "bmi", "age", "genetics"],
        description="Fasting glucose / HbA1c"
    ))
    
    dag.add_node(CausalNode(
        name="inflammation",
        node_type=NodeType.MEDIATOR,
        parents=["diet_quality", "physical_activity", "smoking_status", "bmi", 
                 "stress_level", "sleep_quality"],
        description="Inflammatory markers (CRP)",
        is_observed=False
    ))
    
    # ===== PROXY VARIABLES (Observed) =====
    dag.add_node(CausalNode(
        name="retail_transactions",
        node_type=NodeType.INSTRUMENTAL,
        parents=["diet_quality", "socioeconomic_status"],
        description="Food purchase patterns from retail data"
    ))
    
    dag.add_node(CausalNode(
        name="wearable_metrics",
        node_type=NodeType.INSTRUMENTAL,
        parents=["physical_activity", "sleep_quality"],
        description="Activity and sleep from wearable devices"
    ))
    
    # ===== OUTCOME =====
    dag.add_node(CausalNode(
        name="cvd_outcome",
        node_type=NodeType.OUTCOME,
        parents=["blood_pressure", "cholesterol", "glucose", "bmi", 
                 "smoking_status", "age", "sex", "family_history", 
                 "inflammation", "genetics"],
        description="Cardiovascular disease event"
    ))
    
    # Validate
    is_valid, errors = dag.validate_dag()
    if not is_valid:
        logger.warning(f"DAG validation errors: {errors}")
    else:
        logger.info("CVD causal DAG created and validated successfully")
    
    return dag


class StructuralCausalModel:
    """
    Structural Causal Model for CVD risk.
    Implements Pearl's SCM framework with structural equations.
    """
    
    def __init__(self, dag: CausalDAG):
        """
        Initialize SCM with causal DAG.
        
        Args:
            dag: Causal DAG defining the structure
        """
        self.dag = dag
        self.structural_equations: Dict[str, callable] = {}
        self.noise_distributions: Dict[str, callable] = {}
        self._fitted = False
    
    def set_structural_equation(
        self,
        variable: str,
        equation: callable,
        noise_dist: callable = None
    ):
        """
        Set structural equation for a variable.
        
        Args:
            variable: Variable name
            equation: Function f(parents, noise) -> value
            noise_dist: Noise distribution function
        """
        self.structural_equations[variable] = equation
        if noise_dist:
            self.noise_distributions[variable] = noise_dist
        else:
            self.noise_distributions[variable] = lambda: np.random.normal(0, 1)
    
    def fit(self, data: pd.DataFrame):
        """
        Fit structural equations from observational data.
        
        Args:
            data: Observational data DataFrame
        """
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        
        logger.info("Fitting structural equations from data")
        
        for var_name, node in self.dag.nodes.items():
            if var_name not in data.columns:
                continue
            
            parents = list(node.parents)
            available_parents = [p for p in parents if p in data.columns]
            
            if not available_parents:
                # No parents - use marginal distribution
                values = data[var_name].dropna()
                mean_val = values.mean()
                std_val = values.std()
                
                self.structural_equations[var_name] = lambda pa, n, m=mean_val: m
                self.noise_distributions[var_name] = lambda s=std_val: np.random.normal(0, s)
                continue
            
            X = data[available_parents].values
            y = data[var_name].values
            
            # Remove NaN
            mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
            X, y = X[mask], y[mask]
            
            if len(X) < 10:
                continue
            
            # Fit appropriate model
            if node.node_type == NodeType.OUTCOME or data[var_name].nunique() <= 2:
                # Binary outcome
                model = LogisticRegression(max_iter=1000, random_state=42)
                model.fit(X, y)
                
                def make_equation(m, cols):
                    def eq(parents_dict, noise):
                        x = np.array([[parents_dict.get(c, 0) for c in cols]])
                        prob = m.predict_proba(x)[0, 1]
                        return (prob + noise > 0.5).astype(int)
                    return eq
                
                self.structural_equations[var_name] = make_equation(model, available_parents)
            else:
                # Continuous variable
                model = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
                model.fit(X, y)
                
                residuals = y - model.predict(X)
                residual_std = residuals.std()
                
                def make_equation(m, cols, std):
                    def eq(parents_dict, noise):
                        x = np.array([[parents_dict.get(c, 0) for c in cols]])
                        return m.predict(x)[0] + noise * std
                    return eq
                
                self.structural_equations[var_name] = make_equation(model, available_parents, residual_std)
        
        self._fitted = True
        logger.info(f"Fitted {len(self.structural_equations)} structural equations")
    
    def do(self, interventions: Dict[str, float]) -> 'StructuralCausalModel':
        """
        Apply do-operator (intervention).
        Returns a new SCM with intervened variables.
        
        Args:
            interventions: Dict of variable -> value to set
        
        Returns:
            New SCM with interventions applied
        """
        # Create copy of SCM
        intervened_scm = StructuralCausalModel(self.dag)
        intervened_scm.structural_equations = self.structural_equations.copy()
        intervened_scm.noise_distributions = self.noise_distributions.copy()
        
        # Replace structural equations for intervened variables
        for var, value in interventions.items():
            intervened_scm.structural_equations[var] = lambda pa, n, v=value: v
            intervened_scm.noise_distributions[var] = lambda: 0
        
        return intervened_scm
    
    def sample(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Sample from the SCM (observational or interventional).
        
        Args:
            n_samples: Number of samples
        
        Returns:
            DataFrame with sampled values
        """
        if not self._fitted and not self.structural_equations:
            raise ValueError("SCM must be fitted or have structural equations defined")
        
        # Topological sort of nodes
        sorted_nodes = self._topological_sort()
        
        samples = {node: [] for node in sorted_nodes}
        
        for _ in range(n_samples):
            current_values = {}
            
            for node in sorted_nodes:
                if node not in self.structural_equations:
                    current_values[node] = 0
                    samples[node].append(0)
                    continue
                
                # Get parent values
                parents = self.dag.get_parents(node)
                parent_values = {p: current_values.get(p, 0) for p in parents}
                
                # Sample noise
                noise = self.noise_distributions.get(node, lambda: 0)()
                
                # Apply structural equation
                value = self.structural_equations[node](parent_values, noise)
                current_values[node] = value
                samples[node].append(value)
        
        return pd.DataFrame(samples)
    
    def _topological_sort(self) -> List[str]:
        """Topological sort of DAG nodes."""
        in_degree = {node: len(self.dag.get_parents(node)) for node in self.dag.nodes}
        queue = [node for node, degree in in_degree.items() if degree == 0]
        sorted_nodes = []
        
        while queue:
            node = queue.pop(0)
            sorted_nodes.append(node)
            
            for child in self.dag.get_children(node):
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
        
        return sorted_nodes
    
    def compute_ate(
        self,
        treatment: str,
        outcome: str,
        treatment_values: Tuple[float, float] = (0, 1),
        n_samples: int = 5000
    ) -> Dict[str, float]:
        """
        Compute Average Treatment Effect using do-calculus.
        
        ATE = E[Y | do(T=1)] - E[Y | do(T=0)]
        
        Args:
            treatment: Treatment variable name
            outcome: Outcome variable name
            treatment_values: (control_value, treatment_value)
            n_samples: Number of samples for estimation
        
        Returns:
            Dictionary with ATE and confidence interval
        """
        control_val, treat_val = treatment_values
        
        # Sample under do(T=0)
        scm_control = self.do({treatment: control_val})
        samples_control = scm_control.sample(n_samples)
        y0 = samples_control[outcome].values if outcome in samples_control else np.zeros(n_samples)
        
        # Sample under do(T=1)
        scm_treated = self.do({treatment: treat_val})
        samples_treated = scm_treated.sample(n_samples)
        y1 = samples_treated[outcome].values if outcome in samples_treated else np.zeros(n_samples)
        
        ate = y1.mean() - y0.mean()
        
        # Bootstrap CI
        ate_bootstrap = []
        for _ in range(100):
            idx = np.random.choice(n_samples, n_samples, replace=True)
            ate_b = y1[idx].mean() - y0[idx].mean()
            ate_bootstrap.append(ate_b)
        
        return {
            'ate': ate,
            'ate_lower': np.percentile(ate_bootstrap, 2.5),
            'ate_upper': np.percentile(ate_bootstrap, 97.5),
            'e_y0': y0.mean(),
            'e_y1': y1.mean()
        }
    
    def compute_counterfactual(
        self,
        factual_data: pd.DataFrame,
        intervention: Dict[str, float],
        outcome: str
    ) -> np.ndarray:
        """
        Compute individual counterfactual outcomes.
        
        Args:
            factual_data: Observed data
            intervention: Intervention to apply
            outcome: Outcome variable
        
        Returns:
            Array of counterfactual outcomes
        """
        # For each individual, compute what outcome would have been under intervention
        counterfactual_outcomes = []
        
        for idx, row in factual_data.iterrows():
            # Get factual values
            factual_values = row.to_dict()
            
            # Apply intervention
            intervened_values = factual_values.copy()
            intervened_values.update(intervention)
            
            # Propagate through causal graph
            sorted_nodes = self._topological_sort()
            
            for node in sorted_nodes:
                if node in intervention:
                    continue
                if node not in self.structural_equations:
                    continue
                
                parents = self.dag.get_parents(node)
                parent_values = {p: intervened_values.get(p, 0) for p in parents}
                
                # Use same noise as factual (abduction step)
                noise = 0  # Simplified - would need to infer noise
                
                intervened_values[node] = self.structural_equations[node](parent_values, noise)
            
            counterfactual_outcomes.append(intervened_values.get(outcome, 0))
        
        return np.array(counterfactual_outcomes)


if __name__ == "__main__":
    # Create and test CVD causal DAG
    print("=== Creating CVD Causal DAG ===")
    dag = create_cvd_causal_dag()
    
    print(f"\nNodes: {len(dag.nodes)}")
    print(f"Edges: {len(dag.edges)}")
    
    # Print structure
    print("\n=== Causal Structure ===")
    for name, node in dag.nodes.items():
        parents = list(dag.get_parents(name))
        print(f"{name} ({node.node_type.value})")
        if parents:
            print(f"  <- {parents}")
    
    # Find adjustment set for diet -> CVD
    print("\n=== Causal Identification ===")
    adjustment_set = dag.get_minimal_adjustment_set("diet_quality", "cvd_outcome")
    print(f"Adjustment set for diet_quality -> cvd_outcome: {adjustment_set}")
    
    # Test SCM
    print("\n=== Testing SCM ===")
    scm = StructuralCausalModel(dag)
    
    # Create simple test data
    np.random.seed(42)
    test_data = pd.DataFrame({
        'age': np.random.normal(50, 10, 1000),
        'sex': np.random.binomial(1, 0.5, 1000),
        'diet_quality': np.random.normal(60, 15, 1000),
        'physical_activity': np.random.normal(100, 50, 1000),
        'bmi': np.random.normal(26, 4, 1000),
        'blood_pressure': np.random.normal(125, 15, 1000),
        'cvd_outcome': np.random.binomial(1, 0.15, 1000)
    })
    
    scm.fit(test_data)
    
    # Compute ATE
    ate_result = scm.compute_ate("diet_quality", "cvd_outcome", (40, 80))
    print(f"\nATE of diet_quality (40->80) on cvd_outcome:")
    print(f"  ATE: {ate_result['ate']:.4f}")
    print(f"  95% CI: [{ate_result['ate_lower']:.4f}, {ate_result['ate_upper']:.4f}]")
