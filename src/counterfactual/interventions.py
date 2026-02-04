"""
Behavioral intervention definitions for counterfactual analysis.
Defines specific lifestyle modifications and their expected effects.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InterventionType(Enum):
    """Types of behavioral interventions."""
    INCREASE = "increase"
    DECREASE = "decrease"
    SET = "set"
    MULTIPLY = "multiply"


@dataclass
class BehavioralIntervention:
    """
    Definition of a behavioral intervention.
    
    Attributes:
        name: Intervention name
        target_variable: Variable to modify
        intervention_type: Type of modification
        magnitude: Amount of change
        target_value: Target value (for SET type)
        description: Human-readable description
        expected_effect: Expected effect on CVD risk
    """
    name: str
    target_variable: str
    intervention_type: InterventionType
    magnitude: float = 0.0
    target_value: Optional[float] = None
    description: str = ""
    expected_effect: str = ""
    
    def apply(self, value: float) -> float:
        """
        Apply intervention to a value.
        
        Args:
            value: Original value
        
        Returns:
            Modified value
        """
        if self.intervention_type == InterventionType.INCREASE:
            return value + self.magnitude
        elif self.intervention_type == InterventionType.DECREASE:
            return value - self.magnitude
        elif self.intervention_type == InterventionType.SET:
            return self.target_value
        elif self.intervention_type == InterventionType.MULTIPLY:
            return value * self.magnitude
        else:
            return value
    
    def apply_relative(self, value: float) -> float:
        """
        Apply intervention as relative change.
        
        Args:
            value: Original value
        
        Returns:
            Modified value
        """
        if self.intervention_type == InterventionType.INCREASE:
            return value * (1 + self.magnitude)
        elif self.intervention_type == InterventionType.DECREASE:
            return value * (1 - self.magnitude)
        elif self.intervention_type == InterventionType.SET:
            return self.target_value
        elif self.intervention_type == InterventionType.MULTIPLY:
            return value * self.magnitude
        else:
            return value


class InterventionLibrary:
    """Library of predefined behavioral interventions for CVD risk reduction."""
    
    # Diet interventions
    DIET_IMPROVEMENT = BehavioralIntervention(
        name="diet_improvement",
        target_variable="diet_quality_score",
        intervention_type=InterventionType.INCREASE,
        magnitude=20,  # 20 point improvement on 0-100 scale
        description="Improve diet quality through Mediterranean-style eating",
        expected_effect="10-15% reduction in CVD risk"
    )
    
    REDUCE_PROCESSED_FOOD = BehavioralIntervention(
        name="reduce_processed_food",
        target_variable="pct_unhealthy_spending",
        intervention_type=InterventionType.DECREASE,
        magnitude=0.5,  # 50% reduction
        description="Reduce processed and fast food consumption by 50%",
        expected_effect="8-12% reduction in CVD risk"
    )
    
    INCREASE_FRUITS_VEGETABLES = BehavioralIntervention(
        name="increase_fruits_vegetables",
        target_variable="pct_spending_fruits_vegetables",
        intervention_type=InterventionType.MULTIPLY,
        magnitude=1.5,  # 50% increase
        description="Increase fruit and vegetable consumption by 50%",
        expected_effect="5-10% reduction in CVD risk"
    )
    
    # Physical activity interventions
    INCREASE_STEPS = BehavioralIntervention(
        name="increase_steps",
        target_variable="avg_daily_steps",
        intervention_type=InterventionType.INCREASE,
        magnitude=3000,  # 3000 more steps per day
        description="Increase daily steps by 3000",
        expected_effect="10-15% reduction in CVD risk"
    )
    
    MEET_ACTIVITY_GOAL = BehavioralIntervention(
        name="meet_activity_goal",
        target_variable="pct_steps_goal_met",
        intervention_type=InterventionType.SET,
        target_value=0.8,  # 80% of days meeting goal
        description="Meet 10,000 step goal 80% of days",
        expected_effect="15-20% reduction in CVD risk"
    )
    
    INCREASE_ACTIVE_MINUTES = BehavioralIntervention(
        name="increase_active_minutes",
        target_variable="avg_active_minutes",
        intervention_type=InterventionType.INCREASE,
        magnitude=30,  # 30 more minutes per day
        description="Add 30 minutes of moderate activity daily",
        expected_effect="12-18% reduction in CVD risk"
    )
    
    # Sleep interventions
    OPTIMIZE_SLEEP = BehavioralIntervention(
        name="optimize_sleep",
        target_variable="avg_sleep_duration",
        intervention_type=InterventionType.SET,
        target_value=7.5,  # 7.5 hours
        description="Achieve optimal sleep duration of 7-8 hours",
        expected_effect="5-10% reduction in CVD risk"
    )
    
    IMPROVE_SLEEP_QUALITY = BehavioralIntervention(
        name="improve_sleep_quality",
        target_variable="avg_sleep_quality",
        intervention_type=InterventionType.INCREASE,
        magnitude=15,  # 15 point improvement
        description="Improve sleep quality through sleep hygiene",
        expected_effect="5-8% reduction in CVD risk"
    )
    
    # Stress interventions
    REDUCE_STRESS = BehavioralIntervention(
        name="reduce_stress",
        target_variable="avg_stress_score",
        intervention_type=InterventionType.DECREASE,
        magnitude=20,  # 20 point reduction
        description="Reduce stress through mindfulness and relaxation",
        expected_effect="8-12% reduction in CVD risk"
    )
    
    # Substance use interventions
    QUIT_SMOKING = BehavioralIntervention(
        name="quit_smoking",
        target_variable="smoker",
        intervention_type=InterventionType.SET,
        target_value=0,
        description="Complete smoking cessation",
        expected_effect="35-50% reduction in CVD risk over 5 years"
    )
    
    REDUCE_ALCOHOL = BehavioralIntervention(
        name="reduce_alcohol",
        target_variable="pct_spending_alcohol",
        intervention_type=InterventionType.DECREASE,
        magnitude=0.5,  # 50% reduction
        description="Reduce alcohol consumption by 50%",
        expected_effect="5-10% reduction in CVD risk"
    )
    
    # Clinical interventions
    REDUCE_BMI = BehavioralIntervention(
        name="reduce_bmi",
        target_variable="bmi",
        intervention_type=InterventionType.DECREASE,
        magnitude=2,  # 2 BMI points
        description="Lose weight to reduce BMI by 2 points",
        expected_effect="10-15% reduction in CVD risk"
    )
    
    REDUCE_BLOOD_PRESSURE = BehavioralIntervention(
        name="reduce_blood_pressure",
        target_variable="systolic_bp",
        intervention_type=InterventionType.DECREASE,
        magnitude=10,  # 10 mmHg reduction
        description="Reduce systolic blood pressure by 10 mmHg",
        expected_effect="15-25% reduction in CVD risk"
    )
    
    @classmethod
    def get_all_interventions(cls) -> List[BehavioralIntervention]:
        """Get all predefined interventions."""
        interventions = []
        for attr_name in dir(cls):
            attr = getattr(cls, attr_name)
            if isinstance(attr, BehavioralIntervention):
                interventions.append(attr)
        return interventions
    
    @classmethod
    def get_intervention_by_name(cls, name: str) -> Optional[BehavioralIntervention]:
        """Get intervention by name."""
        for intervention in cls.get_all_interventions():
            if intervention.name == name:
                return intervention
        return None
    
    @classmethod
    def get_interventions_by_category(cls, category: str) -> List[BehavioralIntervention]:
        """Get interventions by category."""
        category_map = {
            'diet': ['diet_improvement', 'reduce_processed_food', 'increase_fruits_vegetables'],
            'activity': ['increase_steps', 'meet_activity_goal', 'increase_active_minutes'],
            'sleep': ['optimize_sleep', 'improve_sleep_quality'],
            'stress': ['reduce_stress'],
            'substance': ['quit_smoking', 'reduce_alcohol'],
            'clinical': ['reduce_bmi', 'reduce_blood_pressure']
        }
        
        names = category_map.get(category, [])
        return [
            intervention for intervention in cls.get_all_interventions()
            if intervention.name in names
        ]


class InterventionBundle:
    """Bundle of multiple interventions applied together."""
    
    def __init__(
        self,
        name: str,
        interventions: List[BehavioralIntervention],
        description: str = ""
    ):
        """
        Initialize intervention bundle.
        
        Args:
            name: Bundle name
            interventions: List of interventions
            description: Bundle description
        """
        self.name = name
        self.interventions = interventions
        self.description = description
    
    def get_target_variables(self) -> List[str]:
        """Get all target variables in the bundle."""
        return [i.target_variable for i in self.interventions]
    
    def apply_to_dataframe(
        self,
        df: pd.DataFrame,
        relative: bool = False
    ) -> pd.DataFrame:
        """
        Apply all interventions to a DataFrame.
        
        Args:
            df: Input DataFrame
            relative: Whether to apply relative changes
        
        Returns:
            Modified DataFrame
        """
        df_modified = df.copy()
        
        for intervention in self.interventions:
            if intervention.target_variable in df_modified.columns:
                if relative:
                    df_modified[intervention.target_variable] = df_modified[
                        intervention.target_variable
                    ].apply(intervention.apply_relative)
                else:
                    df_modified[intervention.target_variable] = df_modified[
                        intervention.target_variable
                    ].apply(intervention.apply)
        
        return df_modified


# Predefined bundles
LIFESTYLE_BUNDLE = InterventionBundle(
    name="comprehensive_lifestyle",
    interventions=[
        InterventionLibrary.DIET_IMPROVEMENT,
        InterventionLibrary.INCREASE_STEPS,
        InterventionLibrary.OPTIMIZE_SLEEP,
        InterventionLibrary.REDUCE_STRESS,
    ],
    description="Comprehensive lifestyle modification program"
)

DIET_EXERCISE_BUNDLE = InterventionBundle(
    name="diet_exercise",
    interventions=[
        InterventionLibrary.DIET_IMPROVEMENT,
        InterventionLibrary.REDUCE_PROCESSED_FOOD,
        InterventionLibrary.INCREASE_ACTIVE_MINUTES,
    ],
    description="Combined diet and exercise intervention"
)

SMOKING_CESSATION_BUNDLE = InterventionBundle(
    name="smoking_cessation_plus",
    interventions=[
        InterventionLibrary.QUIT_SMOKING,
        InterventionLibrary.INCREASE_STEPS,
        InterventionLibrary.REDUCE_STRESS,
    ],
    description="Smoking cessation with activity and stress management"
)


if __name__ == "__main__":
    print("=== Available Interventions ===")
    for intervention in InterventionLibrary.get_all_interventions():
        print(f"\n{intervention.name}:")
        print(f"  Target: {intervention.target_variable}")
        print(f"  Type: {intervention.intervention_type.value}")
        print(f"  Description: {intervention.description}")
        print(f"  Expected effect: {intervention.expected_effect}")
    
    print("\n=== Testing Intervention Application ===")
    test_value = 5000  # steps
    intervention = InterventionLibrary.INCREASE_STEPS
    new_value = intervention.apply(test_value)
    print(f"Original steps: {test_value}")
    print(f"After intervention: {new_value}")
    
    print("\n=== Testing Bundle ===")
    test_df = pd.DataFrame({
        'diet_quality_score': [50, 60, 40],
        'avg_daily_steps': [5000, 8000, 3000],
        'avg_sleep_duration': [6.0, 7.5, 5.5],
        'avg_stress_score': [60, 40, 70]
    })
    
    print("Original:")
    print(test_df)
    
    modified_df = LIFESTYLE_BUNDLE.apply_to_dataframe(test_df)
    print("\nAfter lifestyle bundle:")
    print(modified_df)
