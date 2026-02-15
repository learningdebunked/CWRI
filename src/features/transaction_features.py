"""
Feature extraction from retail transaction data.
Converts raw transactions into aggregated behavioral features.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TransactionFeatureExtractor:
    """Extract features from retail transaction data."""
    
    # Category groupings for health analysis
    HEALTHY_CATEGORIES = ['fruits_vegetables', 'whole_grains', 'lean_protein', 'supplements', 'fitness_equipment']
    UNHEALTHY_CATEGORIES = ['fast_food', 'processed_foods', 'sugary_drinks', 'tobacco']
    VICE_CATEGORIES = ['alcohol', 'tobacco']
    
    def __init__(self, aggregation_windows: List[int] = None):
        """
        Initialize feature extractor.
        
        Args:
            aggregation_windows: List of days for rolling aggregations (e.g., [7, 30, 90])
        """
        self.aggregation_windows = aggregation_windows or [7, 30, 90, 365]
    
    def extract_features(
        self,
        transactions: pd.DataFrame,
        participant_ids: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Extract comprehensive features from transaction data.
        
        Args:
            transactions: DataFrame with transaction records
            participant_ids: Optional list of participant IDs to process
        
        Returns:
            DataFrame with one row per participant and extracted features
        """
        if participant_ids is None:
            participant_ids = transactions['participant_id'].unique()
        
        logger.info(f"Extracting transaction features for {len(participant_ids)} participants")
        
        features_list = []
        
        for pid in participant_ids:
            participant_trans = transactions[transactions['participant_id'] == pid]
            
            if len(participant_trans) == 0:
                continue
            
            features = {'participant_id': pid}
            
            # Basic spending features
            features.update(self._extract_spending_features(participant_trans))
            
            # Category distribution features
            features.update(self._extract_category_features(participant_trans))
            
            # Health score features
            features.update(self._extract_health_score_features(participant_trans))
            
            # Temporal pattern features
            features.update(self._extract_temporal_features(participant_trans))
            
            # Trend features
            features.update(self._extract_trend_features(participant_trans))
            
            features_list.append(features)
        
        df = pd.DataFrame(features_list)
        logger.info(f"Extracted {len(df.columns) - 1} features for {len(df)} participants")
        
        return df
    
    def _extract_spending_features(self, trans: pd.DataFrame) -> Dict:
        """Extract basic spending statistics."""
        features = {}
        
        amounts = trans['amount']
        
        features['total_spending'] = amounts.sum()
        features['avg_transaction_amount'] = amounts.mean()
        features['std_transaction_amount'] = amounts.std()
        features['median_transaction_amount'] = amounts.median()
        features['max_transaction_amount'] = amounts.max()
        features['min_transaction_amount'] = amounts.min()
        features['transaction_count'] = len(trans)
        
        # Spending per week
        if 'transaction_date' in trans.columns:
            dates = pd.to_datetime(trans['transaction_date'], errors='coerce')
            if dates.notna().any():
                date_range = (dates.max() - dates.min()).days
                weeks = max(1, date_range / 7)
                features['spending_per_week'] = features['total_spending'] / weeks
                features['transactions_per_week'] = features['transaction_count'] / weeks
        
        return features
    
    def _extract_category_features(self, trans: pd.DataFrame) -> Dict:
        """Extract category-based spending features."""
        features = {}
        
        total_spending = trans['amount'].sum()
        
        # Spending by category
        category_spending = trans.groupby('category')['amount'].sum()
        
        for category in trans['category'].unique():
            cat_amount = category_spending.get(category, 0)
            features[f'spending_{category}'] = cat_amount
            features[f'pct_spending_{category}'] = cat_amount / total_spending if total_spending > 0 else 0
        
        # Healthy vs unhealthy ratio
        healthy_spending = sum(
            category_spending.get(cat, 0) for cat in self.HEALTHY_CATEGORIES
        )
        unhealthy_spending = sum(
            category_spending.get(cat, 0) for cat in self.UNHEALTHY_CATEGORIES
        )
        
        features['healthy_spending'] = healthy_spending
        features['unhealthy_spending'] = unhealthy_spending
        features['healthy_unhealthy_ratio'] = (
            healthy_spending / unhealthy_spending if unhealthy_spending > 0 else 10.0
        )
        features['pct_healthy_spending'] = healthy_spending / total_spending if total_spending > 0 else 0
        features['pct_unhealthy_spending'] = unhealthy_spending / total_spending if total_spending > 0 else 0
        
        # Vice spending
        vice_spending = sum(
            category_spending.get(cat, 0) for cat in self.VICE_CATEGORIES
        )
        features['vice_spending'] = vice_spending
        features['pct_vice_spending'] = vice_spending / total_spending if total_spending > 0 else 0
        
        # Category diversity (entropy)
        category_probs = category_spending / category_spending.sum()
        features['category_entropy'] = -sum(
            p * np.log(p + 1e-10) for p in category_probs
        )
        
        # Number of unique categories
        features['unique_categories'] = trans['category'].nunique()
        
        return features
    
    def _extract_health_score_features(self, trans: pd.DataFrame) -> Dict:
        """Extract features based on health scores of purchases."""
        features = {}
        
        if 'health_score' not in trans.columns:
            return features
        
        health_scores = trans['health_score']
        amounts = trans['amount']
        
        # Simple statistics
        features['avg_health_score'] = health_scores.mean()
        features['std_health_score'] = health_scores.std()
        features['min_health_score'] = health_scores.min()
        features['max_health_score'] = health_scores.max()
        
        # Weighted by spending amount
        features['weighted_avg_health_score'] = (
            (health_scores * amounts).sum() / amounts.sum()
            if amounts.sum() > 0 else 0
        )
        
        # Proportion of healthy vs unhealthy transactions
        features['pct_healthy_transactions'] = (health_scores > 0).mean()
        features['pct_unhealthy_transactions'] = (health_scores < 0).mean()
        features['pct_very_unhealthy_transactions'] = (health_scores < -0.5).mean()
        
        return features
    
    def _extract_temporal_features(self, trans: pd.DataFrame) -> Dict:
        """Extract temporal pattern features."""
        features = {}
        
        if 'transaction_date' not in trans.columns:
            return features
        
        trans = trans.copy()
        trans['transaction_date'] = pd.to_datetime(trans['transaction_date'])
        
        # Day of week patterns
        trans['day_of_week'] = trans['transaction_date'].dt.dayofweek
        trans['is_weekend'] = trans['day_of_week'].isin([5, 6])
        
        features['pct_weekend_transactions'] = trans['is_weekend'].mean()
        features['weekend_spending_ratio'] = (
            trans[trans['is_weekend']]['amount'].sum() /
            trans[~trans['is_weekend']]['amount'].sum()
            if trans[~trans['is_weekend']]['amount'].sum() > 0 else 1.0
        )
        
        # Weekend health score difference
        if 'health_score' in trans.columns:
            weekend_health = trans[trans['is_weekend']]['health_score'].mean()
            weekday_health = trans[~trans['is_weekend']]['health_score'].mean()
            features['weekend_health_diff'] = weekend_health - weekday_health if not np.isnan(weekend_health) and not np.isnan(weekday_health) else 0
        
        # Time between transactions (regularity)
        trans_sorted = trans.sort_values('transaction_date')
        time_diffs = trans_sorted['transaction_date'].diff().dt.days.dropna()
        
        if len(time_diffs) > 0:
            features['avg_days_between_transactions'] = time_diffs.mean()
            features['std_days_between_transactions'] = time_diffs.std()
            features['transaction_regularity'] = 1 / (1 + time_diffs.std()) if time_diffs.std() > 0 else 1.0
        
        return features
    
    def _extract_trend_features(self, trans: pd.DataFrame) -> Dict:
        """Extract trend features over time."""
        features = {}
        
        if 'transaction_date' not in trans.columns:
            return features
        
        trans = trans.copy()
        trans['transaction_date'] = pd.to_datetime(trans['transaction_date'])
        
        # Split into first and second half
        median_date = trans['transaction_date'].median()
        first_half = trans[trans['transaction_date'] <= median_date]
        second_half = trans[trans['transaction_date'] > median_date]
        
        if len(first_half) > 0 and len(second_half) > 0:
            # Spending trend
            first_avg = first_half['amount'].mean()
            second_avg = second_half['amount'].mean()
            features['spending_trend'] = (second_avg - first_avg) / first_avg if first_avg > 0 else 0
            
            # Health score trend
            if 'health_score' in trans.columns:
                first_health = first_half['health_score'].mean()
                second_health = second_half['health_score'].mean()
                features['health_score_trend'] = second_health - first_health
            
            # Healthy spending trend
            first_healthy = first_half[first_half['category'].isin(self.HEALTHY_CATEGORIES)]['amount'].sum()
            second_healthy = second_half[second_half['category'].isin(self.HEALTHY_CATEGORIES)]['amount'].sum()
            features['healthy_spending_trend'] = (
                (second_healthy - first_healthy) / first_healthy
                if first_healthy > 0 else 0
            )
        
        return features
    
    def extract_windowed_features(
        self,
        transactions: pd.DataFrame,
        reference_date: Optional[pd.Timestamp] = None
    ) -> pd.DataFrame:
        """
        Extract features for multiple time windows.
        
        Args:
            transactions: Transaction DataFrame
            reference_date: Reference date for windows (default: max date in data)
        
        Returns:
            DataFrame with windowed features
        """
        if reference_date is None:
            reference_date = pd.to_datetime(transactions['transaction_date']).max()
        
        all_features = []
        
        for pid in transactions['participant_id'].unique():
            participant_trans = transactions[transactions['participant_id'] == pid].copy()
            participant_trans['transaction_date'] = pd.to_datetime(participant_trans['transaction_date'])
            
            features = {'participant_id': pid}
            
            for window in self.aggregation_windows:
                cutoff_date = reference_date - timedelta(days=window)
                windowed_trans = participant_trans[
                    participant_trans['transaction_date'] >= cutoff_date
                ]
                
                if len(windowed_trans) > 0:
                    window_features = self._extract_spending_features(windowed_trans)
                    window_features.update(self._extract_category_features(windowed_trans))
                    window_features.update(self._extract_health_score_features(windowed_trans))
                    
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
    extractor = TransactionFeatureExtractor()
    features = extractor.extract_features(dataset['transactions'])
    
    print("\n=== Transaction Features ===")
    print(f"Shape: {features.shape}")
    print(f"\nFeature columns:\n{list(features.columns)}")
    print(f"\nSample statistics:")
    print(features.describe())
