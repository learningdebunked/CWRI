"""
Dunnhumby Data Loader for CVD Risk Prediction.

Loads and processes Dunnhumby "The Complete Journey" dataset to extract
grocery shopping patterns and dietary behaviors relevant to cardiovascular health.

Dataset: https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey

Key advantage: Includes household demographics (income, household size, age)
which can be linked to health risk factors.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Product category classifications for CVD risk
HEALTHY_COMMODITIES = [
    'VEGETABLES', 'FRUIT', 'SEAFOOD', 'POULTRY', 'EGGS',
    'YOGURT', 'NUTS', 'WHOLE GRAIN', 'OLIVE OIL', 'FISH'
]

UNHEALTHY_COMMODITIES = [
    'SOFT DRINKS', 'CANDY', 'CHIPS', 'COOKIES', 'ICE CREAM',
    'BACON', 'SAUSAGE', 'HOT DOGS', 'FROZEN PIZZA', 'PASTRY',
    'BEER', 'WINE', 'SPIRITS', 'ENERGY DRINKS'
]

# Income brackets for demographic analysis
INCOME_BRACKETS = {
    'A': '200K+',
    'B': '175-199K',
    'C': '150-174K',
    'D': '125-149K',
    'E': '100-124K',
    'F': '75-99K',
    'G': '50-74K',
    'H': '35-49K',
    'I': '25-34K',
    'J': '15-24K',
    'K': 'Under 15K'
}


class DunnhumbyLoader:
    """
    Load and process Dunnhumby "The Complete Journey" data for CVD risk prediction.
    
    Extracts features including:
    - Dietary patterns from product purchases
    - Shopping frequency and spending patterns
    - Household demographics (income, size, composition)
    - Coupon usage and price sensitivity
    - Temporal shopping patterns
    """
    
    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize Dunnhumby loader.
        
        Args:
            data_path: Path to Dunnhumby dataset directory
        """
        self.data_path = Path(data_path) if data_path else None
        self.transactions = None
        self.products = None
        self.households = None
        self.coupons = None
        self.campaigns = None
        self.household_features = None
        
    def load(self, use_synthetic: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Load Dunnhumby data or generate synthetic equivalent.
        
        Args:
            use_synthetic: Generate synthetic data if real data unavailable
            
        Returns:
            Dictionary with DataFrames for each data type
        """
        if self.data_path and self.data_path.exists():
            return self._load_real_data()
        elif use_synthetic:
            logger.info("Generating synthetic Dunnhumby-like data")
            return self._generate_synthetic_data()
        else:
            raise FileNotFoundError(
                "Dunnhumby data not found. Download from Kaggle or use synthetic=True"
            )
    
    def _load_real_data(self) -> Dict[str, pd.DataFrame]:
        """Load real Dunnhumby data from files."""
        logger.info(f"Loading Dunnhumby data from {self.data_path}")
        
        # Load main tables
        self.transactions = pd.read_csv(self.data_path / 'transaction_data.csv')
        self.products = pd.read_csv(self.data_path / 'product.csv')
        self.households = pd.read_csv(self.data_path / 'hh_demographic.csv')
        
        # Optional tables
        coupon_file = self.data_path / 'coupon.csv'
        if coupon_file.exists():
            self.coupons = pd.read_csv(coupon_file)
        
        campaign_file = self.data_path / 'campaign_desc.csv'
        if campaign_file.exists():
            self.campaigns = pd.read_csv(campaign_file)
        
        return {
            'transactions': self.transactions,
            'products': self.products,
            'households': self.households,
            'coupons': self.coupons,
            'campaigns': self.campaigns
        }
    
    def _generate_synthetic_data(self, n_households: int = 2500,
                                  n_products: int = 500,
                                  n_weeks: int = 104) -> Dict[str, pd.DataFrame]:
        """
        Generate synthetic Dunnhumby-like data.
        
        Based on the actual Dunnhumby dataset structure with:
        - 2,500 households
        - 2 years of transactions
        - Product categories and demographics
        """
        np.random.seed(42)
        
        # Generate households with demographics
        self.households = self._generate_households(n_households)
        
        # Generate products
        self.products = self._generate_products(n_products)
        
        # Generate transactions
        self.transactions = self._generate_transactions(n_households, n_weeks)
        
        logger.info(f"Generated {len(self.transactions)} transactions for {n_households} households")
        
        return {
            'transactions': self.transactions,
            'products': self.products,
            'households': self.households,
            'coupons': None,
            'campaigns': None
        }
    
    def _generate_households(self, n: int) -> pd.DataFrame:
        """Generate household demographics."""
        
        # Age distribution
        age_desc = np.random.choice(
            ['19-24', '25-34', '35-44', '45-54', '55-64', '65+'],
            n, p=[0.05, 0.15, 0.25, 0.25, 0.20, 0.10]
        )
        
        # Income distribution
        income_desc = np.random.choice(
            list(INCOME_BRACKETS.keys()),
            n, p=[0.02, 0.03, 0.05, 0.08, 0.12, 0.15, 0.20, 0.15, 0.10, 0.07, 0.03]
        )
        
        # Household composition
        hh_comp = np.random.choice(
            ['1 Adult', '2 Adults', '1 Adult + Kids', '2 Adults + Kids'],
            n, p=[0.25, 0.35, 0.10, 0.30]
        )
        
        # Household size
        hh_size = np.random.choice(
            ['1', '2', '3', '4', '5+'],
            n, p=[0.20, 0.30, 0.20, 0.20, 0.10]
        )
        
        # Kids
        kids_desc = np.random.choice(
            ['0', '1', '2', '3+'],
            n, p=[0.55, 0.20, 0.18, 0.07]
        )
        
        # Marital status
        marital = np.random.choice(
            ['Married', 'Single', 'Unknown'],
            n, p=[0.50, 0.35, 0.15]
        )
        
        # Homeowner
        homeowner = np.random.choice(
            ['Homeowner', 'Renter', 'Unknown'],
            n, p=[0.60, 0.30, 0.10]
        )
        
        return pd.DataFrame({
            'household_key': range(1, n + 1),
            'AGE_DESC': age_desc,
            'MARITAL_STATUS_CODE': marital,
            'INCOME_DESC': income_desc,
            'HOMEOWNER_DESC': homeowner,
            'HH_COMP_DESC': hh_comp,
            'HOUSEHOLD_SIZE_DESC': hh_size,
            'KID_CATEGORY_DESC': kids_desc
        })
    
    def _generate_products(self, n: int) -> pd.DataFrame:
        """Generate product catalog."""
        
        departments = [
            'GROCERY', 'DAIRY', 'FROZEN', 'MEAT', 'PRODUCE',
            'BAKERY', 'DELI', 'BEVERAGES', 'SNACKS', 'HEALTH'
        ]
        
        commodities = {
            'GROCERY': ['CANNED GOODS', 'PASTA', 'RICE', 'CEREAL', 'CONDIMENTS'],
            'DAIRY': ['MILK', 'CHEESE', 'YOGURT', 'BUTTER', 'EGGS'],
            'FROZEN': ['FROZEN PIZZA', 'ICE CREAM', 'FROZEN MEALS', 'FROZEN VEGETABLES'],
            'MEAT': ['BEEF', 'POULTRY', 'PORK', 'SEAFOOD', 'BACON', 'SAUSAGE'],
            'PRODUCE': ['VEGETABLES', 'FRUIT', 'SALAD', 'HERBS'],
            'BAKERY': ['BREAD', 'PASTRY', 'COOKIES', 'CAKES'],
            'DELI': ['DELI MEAT', 'PREPARED FOODS', 'CHEESE'],
            'BEVERAGES': ['SOFT DRINKS', 'JUICE', 'WATER', 'BEER', 'WINE'],
            'SNACKS': ['CHIPS', 'CANDY', 'NUTS', 'CRACKERS'],
            'HEALTH': ['VITAMINS', 'SUPPLEMENTS', 'ORGANIC']
        }
        
        products = []
        for i in range(n):
            dept = np.random.choice(departments)
            commodity = np.random.choice(commodities[dept])
            
            products.append({
                'PRODUCT_ID': i + 1,
                'DEPARTMENT': dept,
                'COMMODITY_DESC': commodity,
                'SUB_COMMODITY_DESC': f'{commodity}_{np.random.randint(1, 10)}',
                'MANUFACTURER': np.random.randint(1, 100),
                'BRAND': f'Brand_{np.random.randint(1, 50)}'
            })
        
        return pd.DataFrame(products)
    
    def _generate_transactions(self, n_households: int, n_weeks: int) -> pd.DataFrame:
        """Generate transaction data."""
        
        transactions = []
        basket_id = 1
        
        for hh_id in range(1, n_households + 1):
            # Household shopping frequency (baskets per week)
            shop_freq = np.random.exponential(1.5) + 0.5
            
            for week in range(1, n_weeks + 1):
                # Number of shopping trips this week
                n_trips = np.random.poisson(shop_freq)
                
                for _ in range(n_trips):
                    # Day of week (0=Sunday)
                    day = np.random.choice(range(7), p=[0.15, 0.10, 0.10, 0.12, 0.13, 0.18, 0.22])
                    
                    # Number of items in basket
                    n_items = np.random.poisson(12) + 1
                    
                    # Select products
                    products = np.random.choice(
                        self.products['PRODUCT_ID'].values,
                        size=min(n_items, len(self.products)),
                        replace=False
                    )
                    
                    for prod_id in products:
                        quantity = np.random.choice([1, 2, 3], p=[0.7, 0.2, 0.1])
                        sales_value = np.random.lognormal(1.5, 0.8) * quantity
                        
                        transactions.append({
                            'household_key': hh_id,
                            'BASKET_ID': basket_id,
                            'WEEK_NO': week,
                            'DAY': day,
                            'PRODUCT_ID': prod_id,
                            'QUANTITY': quantity,
                            'SALES_VALUE': round(sales_value, 2),
                            'STORE_ID': np.random.randint(1, 20),
                            'RETAIL_DISC': round(np.random.exponential(0.5), 2),
                            'TRANS_TIME': np.random.randint(800, 2100),
                            'COUPON_DISC': round(np.random.exponential(0.2) if np.random.random() < 0.1 else 0, 2)
                        })
                    
                    basket_id += 1
        
        return pd.DataFrame(transactions)
    
    def extract_household_features(self) -> pd.DataFrame:
        """
        Extract CVD-relevant features for each household.
        
        Returns:
            DataFrame with household-level dietary and shopping features
        """
        if self.transactions is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        # Merge transactions with products
        merged = self.transactions.merge(self.products, on='PRODUCT_ID')
        
        # Classify products
        merged['is_healthy'] = merged['COMMODITY_DESC'].str.upper().apply(
            lambda x: any(h in x for h in HEALTHY_COMMODITIES)
        )
        merged['is_unhealthy'] = merged['COMMODITY_DESC'].str.upper().apply(
            lambda x: any(u in x for u in UNHEALTHY_COMMODITIES)
        )
        
        # Aggregate by household
        hh_agg = merged.groupby('household_key').agg({
            'BASKET_ID': 'nunique',
            'PRODUCT_ID': 'count',
            'SALES_VALUE': 'sum',
            'QUANTITY': 'sum',
            'is_healthy': 'sum',
            'is_unhealthy': 'sum',
            'RETAIL_DISC': 'sum',
            'COUPON_DISC': 'sum',
            'DEPARTMENT': 'nunique',
            'COMMODITY_DESC': 'nunique',
            'WEEK_NO': 'nunique',
            'DAY': lambda x: x.mode().iloc[0] if len(x) > 0 else 0,
            'TRANS_TIME': 'mean'
        }).reset_index()
        
        hh_agg.columns = [
            'household_key', 'n_baskets', 'n_items_total', 'total_spend',
            'total_quantity', 'healthy_items', 'unhealthy_items',
            'total_retail_disc', 'total_coupon_disc',
            'dept_diversity', 'commodity_diversity', 'active_weeks',
            'preferred_day', 'avg_trans_time'
        ]
        
        # Calculate derived features
        hh_agg['healthy_ratio'] = (
            hh_agg['healthy_items'] / 
            (hh_agg['healthy_items'] + hh_agg['unhealthy_items'] + 1)
        )
        
        hh_agg['unhealthy_ratio'] = (
            hh_agg['unhealthy_items'] / 
            (hh_agg['healthy_items'] + hh_agg['unhealthy_items'] + 1)
        )
        
        hh_agg['avg_basket_size'] = hh_agg['n_items_total'] / hh_agg['n_baskets']
        hh_agg['avg_basket_value'] = hh_agg['total_spend'] / hh_agg['n_baskets']
        hh_agg['shopping_frequency'] = hh_agg['n_baskets'] / hh_agg['active_weeks']
        
        # Price sensitivity
        hh_agg['discount_ratio'] = (
            (hh_agg['total_retail_disc'] + hh_agg['total_coupon_disc']) / 
            (hh_agg['total_spend'] + 1)
        )
        
        # Diet quality score
        hh_agg['diet_quality_score'] = (
            hh_agg['healthy_ratio'] * 50 +
            (hh_agg['commodity_diversity'] / hh_agg['commodity_diversity'].max()) * 25 +
            (1 - hh_agg['unhealthy_ratio']) * 25
        ).clip(0, 100)
        
        # Merge with demographics
        if self.households is not None:
            hh_agg = hh_agg.merge(self.households, on='household_key', how='left')
            
            # Encode demographics
            hh_agg['age_numeric'] = hh_agg['AGE_DESC'].map({
                '19-24': 22, '25-34': 30, '35-44': 40,
                '45-54': 50, '55-64': 60, '65+': 70
            }).fillna(45)
            
            hh_agg['income_numeric'] = hh_agg['INCOME_DESC'].map({
                'A': 225, 'B': 187, 'C': 162, 'D': 137, 'E': 112,
                'F': 87, 'G': 62, 'H': 42, 'I': 30, 'J': 20, 'K': 10
            }).fillna(60)
            
            hh_agg['hh_size_numeric'] = hh_agg['HOUSEHOLD_SIZE_DESC'].map({
                '1': 1, '2': 2, '3': 3, '4': 4, '5+': 5
            }).fillna(2)
            
            hh_agg['has_kids'] = (hh_agg['KID_CATEGORY_DESC'] != '0').astype(int)
            hh_agg['is_married'] = (hh_agg['MARITAL_STATUS_CODE'] == 'Married').astype(int)
            hh_agg['is_homeowner'] = (hh_agg['HOMEOWNER_DESC'] == 'Homeowner').astype(int)
        
        self.household_features = hh_agg
        logger.info(f"Extracted features for {len(hh_agg)} households")
        
        return hh_agg
    
    def get_cvd_features(self) -> Tuple[np.ndarray, List[str]]:
        """
        Get feature matrix for CVD risk prediction.
        
        Returns:
            Tuple of (feature_matrix, feature_names)
        """
        if self.household_features is None:
            self.extract_household_features()
        
        feature_cols = [
            'healthy_ratio', 'unhealthy_ratio', 'diet_quality_score',
            'avg_basket_size', 'avg_basket_value', 'shopping_frequency',
            'dept_diversity', 'commodity_diversity', 'discount_ratio'
        ]
        
        # Add demographics if available
        if 'age_numeric' in self.household_features.columns:
            feature_cols.extend([
                'age_numeric', 'income_numeric', 'hh_size_numeric',
                'has_kids', 'is_married', 'is_homeowner'
            ])
        
        X = self.household_features[feature_cols].values
        X = np.nan_to_num(X, nan=0.0)
        
        return X, feature_cols
    
    def generate_synthetic_outcomes(self) -> pd.DataFrame:
        """
        Generate synthetic CVD outcomes based on dietary patterns and demographics.
        
        Returns:
            DataFrame with household features and CVD outcomes
        """
        if self.household_features is None:
            self.extract_household_features()
        
        df = self.household_features.copy()
        n = len(df)
        
        # Use demographics if available, otherwise generate
        if 'age_numeric' not in df.columns:
            df['age_numeric'] = np.random.normal(50, 15, n).clip(25, 80)
        
        # Generate additional health-related features
        df['bmi'] = np.random.normal(27, 5, n).clip(18, 45)
        df['sex'] = np.random.binomial(1, 0.48, n)
        
        # Calculate CVD risk based on diet, demographics, and socioeconomic factors
        risk_score = (
            0.03 * (df['age_numeric'] - 30) / 50 +
            0.08 * df['sex'] +
            0.04 * (df['bmi'] - 20) / 25 -
            0.12 * df['healthy_ratio'] +
            0.10 * df['unhealthy_ratio'] -
            0.04 * (df['diet_quality_score'] / 100) -
            0.03 * (df.get('income_numeric', 60) / 200)  # Higher income = lower risk
        )
        
        # Convert to probability
        prob = 1 / (1 + np.exp(-4 * (risk_score - 0.10)))
        df['cvd_risk_prob'] = prob
        df['cvd_outcome'] = np.random.binomial(1, prob)
        
        # Generate time-to-event for survival analysis
        baseline_hazard = 0.005
        hazard = baseline_hazard * np.exp(4 * risk_score)
        df['time_to_event'] = np.random.exponential(1 / hazard).clip(0.5, 15)
        df['event_observed'] = df['cvd_outcome']
        
        return df


def create_dunnhumby_cvd_dataset(
    data_path: Optional[str] = None,
    n_households: int = 2500
) -> Dict[str, Any]:
    """
    Convenience function to create Dunnhumby-based CVD dataset.
    
    Args:
        data_path: Path to Dunnhumby data (None for synthetic)
        n_households: Number of households for synthetic data
        
    Returns:
        Dictionary with data and features
    """
    loader = DunnhumbyLoader(data_path)
    data = loader.load(use_synthetic=(data_path is None))
    
    features_df = loader.extract_household_features()
    outcomes_df = loader.generate_synthetic_outcomes()
    
    X, feature_names = loader.get_cvd_features()
    y = outcomes_df['cvd_outcome'].values
    
    return {
        'raw_data': data,
        'household_features': features_df,
        'outcomes': outcomes_df,
        'X': X,
        'y': y,
        'feature_names': feature_names,
        'time_to_event': outcomes_df['time_to_event'].values,
        'event_observed': outcomes_df['event_observed'].values
    }


if __name__ == "__main__":
    print("=== Testing Dunnhumby Loader ===")
    
    # Test with synthetic data
    result = create_dunnhumby_cvd_dataset(n_households=500)
    
    print(f"\nDataset Summary:")
    print(f"  Households: {len(result['household_features'])}")
    print(f"  Transactions: {len(result['raw_data']['transactions'])}")
    print(f"  Features: {result['X'].shape[1]}")
    print(f"  Feature names: {result['feature_names']}")
    print(f"  CVD event rate: {result['y'].mean():.2%}")
    
    print(f"\nSample household features:")
    cols = ['household_key', 'healthy_ratio', 'diet_quality_score', 
            'age_numeric', 'income_numeric']
    available_cols = [c for c in cols if c in result['household_features'].columns]
    print(result['household_features'][available_cols].head())
