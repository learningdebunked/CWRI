"""
Instacart Data Loader for CVD Risk Prediction.

Loads and processes Instacart Market Basket Analysis dataset to extract
dietary patterns and food purchase behaviors relevant to cardiovascular health.

Dataset: https://www.kaggle.com/datasets/yasserh/instacart-online-grocery-basket-analysis-dataset
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Food category classifications for CVD risk
HEALTHY_DEPARTMENTS = ['produce', 'dairy eggs', 'meat seafood']
UNHEALTHY_DEPARTMENTS = ['snacks', 'beverages', 'frozen', 'alcohol']

HEALTHY_AISLES = [
    'fresh vegetables', 'fresh fruits', 'packaged vegetables fruits',
    'fresh herbs', 'tofu meat alternatives', 'nuts seeds dried fruit',
    'yogurt', 'eggs', 'fresh fish', 'poultry counter'
]

UNHEALTHY_AISLES = [
    'soft drinks', 'energy drinks sports drinks', 'chips pretzels',
    'cookies cakes', 'candy chocolate', 'ice cream ice', 'frozen pizza',
    'instant foods', 'packaged cheese', 'hot dogs bacon sausage',
    'red wines', 'white wines', 'beers coolers'
]


class InstacartLoader:
    """
    Load and process Instacart data for CVD risk prediction.
    
    Extracts dietary patterns including:
    - Healthy vs unhealthy food ratios
    - Shopping frequency and timing patterns
    - Diet diversity scores
    - Reorder behavior (diet consistency)
    """
    
    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize Instacart loader.
        
        Args:
            data_path: Path to Instacart dataset directory
        """
        self.data_path = Path(data_path) if data_path else None
        self.orders = None
        self.order_products = None
        self.products = None
        self.departments = None
        self.aisles = None
        self.user_features = None
        
    def load(self, use_synthetic: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Load Instacart data or generate synthetic equivalent.
        
        Args:
            use_synthetic: Generate synthetic data if real data unavailable
            
        Returns:
            Dictionary with DataFrames for each data type
        """
        if self.data_path and self.data_path.exists():
            return self._load_real_data()
        elif use_synthetic:
            logger.info("Generating synthetic Instacart-like data")
            return self._generate_synthetic_data()
        else:
            raise FileNotFoundError(
                "Instacart data not found. Download from Kaggle or use synthetic=True"
            )
    
    def _load_real_data(self) -> Dict[str, pd.DataFrame]:
        """Load real Instacart data from files."""
        logger.info(f"Loading Instacart data from {self.data_path}")
        
        self.orders = pd.read_csv(self.data_path / 'orders.csv')
        self.products = pd.read_csv(self.data_path / 'products.csv')
        self.departments = pd.read_csv(self.data_path / 'departments.csv')
        self.aisles = pd.read_csv(self.data_path / 'aisles.csv')
        
        # Load order products (prior + train)
        prior = pd.read_csv(self.data_path / 'order_products__prior.csv')
        train = pd.read_csv(self.data_path / 'order_products__train.csv')
        self.order_products = pd.concat([prior, train], ignore_index=True)
        
        return {
            'orders': self.orders,
            'order_products': self.order_products,
            'products': self.products,
            'departments': self.departments,
            'aisles': self.aisles
        }
    
    def _generate_synthetic_data(self, n_users: int = 5000, 
                                  n_products: int = 1000) -> Dict[str, pd.DataFrame]:
        """Generate synthetic Instacart-like data."""
        np.random.seed(42)
        
        # Generate departments
        dept_names = [
            'produce', 'dairy eggs', 'snacks', 'beverages', 'frozen',
            'bakery', 'canned goods', 'meat seafood', 'breakfast',
            'pantry', 'alcohol', 'household', 'babies', 'international',
            'deli', 'personal care', 'pets', 'dry goods pasta',
            'bulk', 'missing', 'other'
        ]
        self.departments = pd.DataFrame({
            'department_id': range(1, len(dept_names) + 1),
            'department': dept_names
        })
        
        # Generate aisles
        aisle_names = [
            'fresh vegetables', 'fresh fruits', 'packaged vegetables fruits',
            'yogurt', 'milk', 'eggs', 'cheese', 'cream',
            'chips pretzels', 'cookies cakes', 'candy chocolate',
            'soft drinks', 'water seltzer sparkling water', 'juice nectars',
            'frozen pizza', 'ice cream ice', 'frozen meals',
            'bread', 'tortillas flat bread', 'breakfast bakery',
            'fresh fish', 'fresh poultry', 'fresh meat',
            'cereal', 'granola', 'energy bars',
            'pasta', 'rice', 'canned vegetables',
            'red wines', 'white wines', 'beers coolers',
            'soap', 'deodorants', 'vitamins supplements',
            'baby food formula', 'diapers wipes',
            'dog food care', 'cat food care',
            'nuts seeds dried fruit', 'trail mix snack mix',
            'hot dogs bacon sausage', 'packaged cheese',
            'instant foods', 'energy drinks sports drinks'
        ]
        
        # Assign aisles to departments
        aisle_dept_map = {
            'fresh vegetables': 1, 'fresh fruits': 1, 'packaged vegetables fruits': 1,
            'yogurt': 2, 'milk': 2, 'eggs': 2, 'cheese': 2, 'cream': 2,
            'chips pretzels': 3, 'cookies cakes': 3, 'candy chocolate': 3,
            'soft drinks': 4, 'water seltzer sparkling water': 4, 'juice nectars': 4,
            'frozen pizza': 5, 'ice cream ice': 5, 'frozen meals': 5,
            'bread': 6, 'tortillas flat bread': 6, 'breakfast bakery': 6,
            'fresh fish': 8, 'fresh poultry': 8, 'fresh meat': 8,
            'cereal': 9, 'granola': 9, 'energy bars': 9,
            'pasta': 18, 'rice': 18, 'canned vegetables': 7,
            'red wines': 11, 'white wines': 11, 'beers coolers': 11,
            'soap': 16, 'deodorants': 16, 'vitamins supplements': 16,
            'baby food formula': 13, 'diapers wipes': 13,
            'dog food care': 17, 'cat food care': 17,
            'nuts seeds dried fruit': 19, 'trail mix snack mix': 19,
            'hot dogs bacon sausage': 8, 'packaged cheese': 2,
            'instant foods': 10, 'energy drinks sports drinks': 4
        }
        
        self.aisles = pd.DataFrame({
            'aisle_id': range(1, len(aisle_names) + 1),
            'aisle': aisle_names
        })
        
        # Generate products
        products_list = []
        for i in range(n_products):
            aisle_idx = np.random.randint(0, len(aisle_names))
            aisle_name = aisle_names[aisle_idx]
            dept_id = aisle_dept_map.get(aisle_name, 21)
            
            products_list.append({
                'product_id': i + 1,
                'product_name': f'Product_{i+1}',
                'aisle_id': aisle_idx + 1,
                'department_id': dept_id
            })
        
        self.products = pd.DataFrame(products_list)
        
        # Generate orders
        orders_list = []
        order_id = 1
        
        for user_id in range(1, n_users + 1):
            n_orders = np.random.poisson(15) + 1
            days_since = 0
            
            for order_num in range(n_orders):
                orders_list.append({
                    'order_id': order_id,
                    'user_id': user_id,
                    'eval_set': 'prior' if order_num < n_orders - 1 else 'train',
                    'order_number': order_num + 1,
                    'order_dow': np.random.randint(0, 7),
                    'order_hour_of_day': np.random.choice(
                        range(24), 
                        p=self._get_hour_distribution()
                    ),
                    'days_since_prior_order': days_since if order_num > 0 else np.nan
                })
                order_id += 1
                days_since = np.random.exponential(7) + 1
        
        self.orders = pd.DataFrame(orders_list)
        
        # Generate order products
        order_products_list = []
        
        for _, order in self.orders.iterrows():
            n_items = np.random.poisson(8) + 1
            products_in_order = np.random.choice(
                self.products['product_id'].values,
                size=min(n_items, n_products),
                replace=False
            )
            
            for add_order, prod_id in enumerate(products_in_order, 1):
                order_products_list.append({
                    'order_id': order['order_id'],
                    'product_id': prod_id,
                    'add_to_cart_order': add_order,
                    'reordered': np.random.binomial(1, 0.6)
                })
        
        self.order_products = pd.DataFrame(order_products_list)
        
        logger.info(f"Generated {len(self.orders)} orders for {n_users} users")
        
        return {
            'orders': self.orders,
            'order_products': self.order_products,
            'products': self.products,
            'departments': self.departments,
            'aisles': self.aisles
        }
    
    def _get_hour_distribution(self) -> np.ndarray:
        """Get realistic shopping hour distribution."""
        hours = np.zeros(24)
        hours[8:12] = [0.05, 0.08, 0.10, 0.10]
        hours[12:18] = [0.08, 0.07, 0.08, 0.09, 0.10, 0.08]
        hours[18:22] = [0.06, 0.05, 0.03, 0.02]
        hours[0:8] = 0.01
        hours = hours / hours.sum()
        return hours
    
    def extract_user_features(self) -> pd.DataFrame:
        """
        Extract CVD-relevant features for each user.
        
        Returns:
            DataFrame with user-level dietary features
        """
        if self.orders is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        # Merge all data
        merged = self.order_products.merge(self.orders, on='order_id')
        merged = merged.merge(self.products, on='product_id')
        merged = merged.merge(self.departments, on='department_id')
        merged = merged.merge(self.aisles, on='aisle_id')
        
        # Classify products
        merged['is_healthy_dept'] = merged['department'].isin(HEALTHY_DEPARTMENTS)
        merged['is_unhealthy_dept'] = merged['department'].isin(UNHEALTHY_DEPARTMENTS)
        merged['is_healthy_aisle'] = merged['aisle'].isin(HEALTHY_AISLES)
        merged['is_unhealthy_aisle'] = merged['aisle'].isin(UNHEALTHY_AISLES)
        
        # Aggregate by user
        user_features = merged.groupby('user_id').agg({
            'order_id': 'nunique',
            'product_id': 'count',
            'is_healthy_dept': 'sum',
            'is_unhealthy_dept': 'sum',
            'is_healthy_aisle': 'sum',
            'is_unhealthy_aisle': 'sum',
            'reordered': 'mean',
            'order_dow': lambda x: x.mode().iloc[0] if len(x) > 0 else 0,
            'order_hour_of_day': 'mean',
            'department_id': 'nunique',
            'aisle_id': 'nunique'
        }).reset_index()
        
        user_features.columns = [
            'user_id', 'n_orders', 'n_items_total',
            'healthy_dept_items', 'unhealthy_dept_items',
            'healthy_aisle_items', 'unhealthy_aisle_items',
            'reorder_rate', 'preferred_dow', 'avg_order_hour',
            'dept_diversity', 'aisle_diversity'
        ]
        
        # Calculate ratios
        user_features['healthy_ratio'] = (
            user_features['healthy_aisle_items'] / 
            (user_features['healthy_aisle_items'] + user_features['unhealthy_aisle_items'] + 1)
        )
        
        user_features['unhealthy_ratio'] = (
            user_features['unhealthy_aisle_items'] / 
            (user_features['healthy_aisle_items'] + user_features['unhealthy_aisle_items'] + 1)
        )
        
        # Diet quality score (0-100)
        user_features['diet_quality_score'] = (
            user_features['healthy_ratio'] * 60 +
            (user_features['aisle_diversity'] / user_features['aisle_diversity'].max()) * 20 +
            (1 - user_features['unhealthy_ratio']) * 20
        ).clip(0, 100)
        
        # Shopping patterns
        user_features['items_per_order'] = (
            user_features['n_items_total'] / user_features['n_orders']
        )
        
        # Order frequency from orders table
        order_freq = self.orders.groupby('user_id')['days_since_prior_order'].mean()
        user_features = user_features.merge(
            order_freq.reset_index().rename(columns={'days_since_prior_order': 'avg_days_between_orders'}),
            on='user_id',
            how='left'
        )
        user_features['avg_days_between_orders'] = user_features['avg_days_between_orders'].fillna(7)
        
        self.user_features = user_features
        logger.info(f"Extracted features for {len(user_features)} users")
        
        return user_features
    
    def get_cvd_features(self) -> Tuple[np.ndarray, List[str]]:
        """
        Get feature matrix for CVD risk prediction.
        
        Returns:
            Tuple of (feature_matrix, feature_names)
        """
        if self.user_features is None:
            self.extract_user_features()
        
        feature_cols = [
            'healthy_ratio', 'unhealthy_ratio', 'diet_quality_score',
            'reorder_rate', 'dept_diversity', 'aisle_diversity',
            'items_per_order', 'avg_days_between_orders', 'avg_order_hour'
        ]
        
        X = self.user_features[feature_cols].values
        X = np.nan_to_num(X, nan=0.0)
        
        return X, feature_cols
    
    def generate_synthetic_outcomes(self, 
                                     demographics: Optional[pd.DataFrame] = None
                                     ) -> pd.DataFrame:
        """
        Generate synthetic CVD outcomes based on dietary patterns.
        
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
        
        # Calculate CVD risk based on diet and demographics
        risk_score = (
            0.03 * (df['age'] - 30) / 50 +
            0.08 * df['sex'] +
            0.04 * (df['bmi'] - 20) / 25 -
            0.15 * df['healthy_ratio'] +
            0.12 * df['unhealthy_ratio'] -
            0.05 * (df['diet_quality_score'] / 100) +
            0.02 * (df['avg_days_between_orders'] / 30)
        )
        
        # Convert to probability
        prob = 1 / (1 + np.exp(-4 * (risk_score - 0.15)))
        df['cvd_risk_prob'] = prob
        df['cvd_outcome'] = np.random.binomial(1, prob)
        
        # Generate time-to-event for survival analysis
        baseline_hazard = 0.005
        hazard = baseline_hazard * np.exp(4 * risk_score)
        df['time_to_event'] = np.random.exponential(1 / hazard).clip(0.5, 15)
        df['event_observed'] = df['cvd_outcome']
        
        return df


def create_instacart_cvd_dataset(
    data_path: Optional[str] = None,
    n_users: int = 5000
) -> Dict[str, Any]:
    """
    Convenience function to create Instacart-based CVD dataset.
    
    Args:
        data_path: Path to Instacart data (None for synthetic)
        n_users: Number of users for synthetic data
        
    Returns:
        Dictionary with data and features
    """
    loader = InstacartLoader(data_path)
    data = loader.load(use_synthetic=(data_path is None))
    
    features_df = loader.extract_user_features()
    outcomes_df = loader.generate_synthetic_outcomes()
    
    X, feature_names = loader.get_cvd_features()
    y = outcomes_df['cvd_outcome'].values
    
    return {
        'raw_data': data,
        'user_features': features_df,
        'outcomes': outcomes_df,
        'X': X,
        'y': y,
        'feature_names': feature_names,
        'time_to_event': outcomes_df['time_to_event'].values,
        'event_observed': outcomes_df['event_observed'].values
    }


if __name__ == "__main__":
    print("=== Testing Instacart Loader ===")
    
    # Test with synthetic data
    result = create_instacart_cvd_dataset(n_users=1000)
    
    print(f"\nDataset Summary:")
    print(f"  Users: {len(result['user_features'])}")
    print(f"  Features: {result['X'].shape[1]}")
    print(f"  Feature names: {result['feature_names']}")
    print(f"  CVD event rate: {result['y'].mean():.2%}")
    
    print(f"\nSample user features:")
    print(result['user_features'].head())
