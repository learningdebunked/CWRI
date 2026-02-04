#!/usr/bin/env python3
"""
Script to download public datasets for CVD risk prediction.
Downloads UCI Heart Disease, generates synthetic data for demonstration.
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.data_loader import DataLoader
from src.data.synthetic_generator import SyntheticDataGenerator
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Download and prepare all datasets."""
    
    print("=" * 60)
    print("CVD Risk Prediction - Data Download Script")
    print("=" * 60)
    
    # Initialize data loader
    data_dir = project_root / "data"
    loader = DataLoader(data_dir=str(data_dir))
    
    # 1. Download UCI Heart Disease Dataset
    print("\n[1/3] Downloading UCI Heart Disease Dataset...")
    try:
        uci_df = loader.load_uci_heart_disease(['cleveland'])
        print(f"  ✓ Downloaded {len(uci_df)} records")
        print(f"  ✓ Columns: {list(uci_df.columns)}")
        print(f"  ✓ Target distribution: {dict(uci_df['target'].value_counts())}")
    except Exception as e:
        print(f"  ✗ Error downloading UCI data: {e}")
    
    # 2. Load/Generate Framingham-like data
    print("\n[2/3] Loading Framingham Dataset...")
    try:
        fram_df = loader.load_framingham()
        print(f"  ✓ Loaded {len(fram_df)} records")
        if 'TenYearCHD' in fram_df.columns:
            print(f"  ✓ Target distribution: {dict(fram_df['TenYearCHD'].value_counts())}")
    except Exception as e:
        print(f"  ✗ Error loading Framingham data: {e}")
    
    # 3. Generate synthetic behavioral data
    print("\n[3/3] Generating Synthetic Behavioral Data...")
    try:
        generator = SyntheticDataGenerator(random_seed=42)
        
        dataset = generator.generate_complete_dataset(
            n_participants=5000,
            days=365
        )
        
        # Save synthetic data
        synthetic_dir = data_dir / "synthetic"
        generator.save_dataset(dataset, str(synthetic_dir))
        
        print(f"  ✓ Generated {len(dataset['profiles'])} participant profiles")
        print(f"  ✓ Generated {len(dataset['transactions'])} transactions")
        print(f"  ✓ Generated {len(dataset['wearables'])} wearable records")
        print(f"  ✓ CVD outcome distribution: {dict(dataset['profiles']['cvd_outcome'].value_counts())}")
        
    except Exception as e:
        print(f"  ✗ Error generating synthetic data: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print("=" * 60)
    
    # Print data summary
    print("\nData Directory Structure:")
    for subdir in ['raw', 'processed', 'synthetic']:
        subdir_path = data_dir / subdir
        if subdir_path.exists():
            files = list(subdir_path.glob('*'))
            print(f"  {subdir}/")
            for f in files:
                size = f.stat().st_size / 1024  # KB
                print(f"    - {f.name} ({size:.1f} KB)")


if __name__ == "__main__":
    main()
