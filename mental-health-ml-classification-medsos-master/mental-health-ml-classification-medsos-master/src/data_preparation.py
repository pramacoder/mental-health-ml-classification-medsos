"""
Data Preparation Module for Happiness Index Prediction
Handles loading, merging, and cleaning datasets from multiple sources
"""
import pandas as pd
import numpy as np
from pathlib import Path
import kagglehub
import warnings
warnings.filterwarnings('ignore')

from config import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, 
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN
)


def download_kaggle_datasets():
    """
    Download both datasets from Kaggle
    
    Returns:
        tuple: (dataset1_path, dataset2_path) or None if download fails
    """
    print("=" * 60)
    print("DOWNLOADING DATASETS FROM KAGGLE")
    print("=" * 60)
    
    dataset_paths = []
    
    try:
        # Dataset 1
        print("\n[1/2] Downloading Dataset 1...")
        print("Source: https://www.kaggle.com/code/anikethbhosale/kaggel-1-mental-health-social-media-balance")
        dataset1_path = kagglehub.dataset_download("anikethbhosale/kaggel-1-mental-health-social-media-balance")
        print(f"✓ Dataset 1 downloaded to: {dataset1_path}")
        dataset_paths.append(dataset1_path)
        
        # Dataset 2
        print("\n[2/2] Downloading Dataset 2...")
        print("Source: https://www.kaggle.com/code/anikethbhosale/kaggel-2-mental-health-social-media-balance")
        dataset2_path = kagglehub.dataset_download("anikethbhosale/kaggel-2-mental-health-social-media-balance")
        print(f"✓ Dataset 2 downloaded to: {dataset2_path}")
        dataset_paths.append(dataset2_path)
        
        return tuple(dataset_paths)
        
    except Exception as e:
        print(f"\n⚠ Warning: Error downloading from Kaggle: {str(e)}")
        print("Will attempt to use local dataset if available...")
        return None


def load_local_datasets():
    """
    Load all CSV datasets from local data/raw directory
    
    Returns:
        list: List of DataFrames loaded from CSV files
    """
    datasets = []
    
    # Find all CSV files in raw data directory
    csv_files = list(RAW_DATA_DIR.glob("*.csv"))
    
    if len(csv_files) == 0:
        print(f"\n[WARNING] No CSV files found in: {RAW_DATA_DIR}")
        return datasets
    
    print(f"\n[INFO] Found {len(csv_files)} CSV file(s) in {RAW_DATA_DIR}:")
    
    for csv_file in csv_files:
        try:
            print(f"  - Loading: {csv_file.name}")
            df = pd.read_csv(csv_file)
            print(f"    Shape: {df.shape}, Columns: {len(df.columns)}")
            datasets.append(df)
        except Exception as e:
            print(f"    [ERROR] Failed to load {csv_file.name}: {str(e)}")
    
    return datasets


def load_dataset_from_path(dataset_path):
    """
    Load dataset from a given path (handles multiple CSV files)
    
    Args:
        dataset_path: Path to dataset directory or file
        
    Returns:
        pd.DataFrame: Loaded dataset or None
    """
    path = Path(dataset_path)
    
    if path.is_file() and path.suffix == '.csv':
        return pd.read_csv(path)
    elif path.is_dir():
        # Find CSV files in directory
        csv_files = list(path.glob("*.csv"))
        if csv_files:
            # Load first CSV file found
            return pd.read_csv(csv_files[0])
    
    return None


def explore_dataset(df, dataset_name="Dataset"):
    """
    Explore dataset structure and quality
    
    Args:
        df: DataFrame to explore
        dataset_name: Name of the dataset for reporting
    """
    print(f"\n{'='*60}")
    print(f"EXPLORING {dataset_name.upper()}")
    print(f"{'='*60}")
    
    print(f"\n📊 Basic Information:")
    print(f"  Shape: {df.shape} (rows, columns)")
    print(f"  Columns: {list(df.columns)}")
    
    print(f"\n📋 Data Types:")
    print(df.dtypes)
    
    print(f"\n🔍 Missing Values:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Missing %': missing_pct
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0]
    if len(missing_df) > 0:
        print(missing_df)
    else:
        print("  ✓ No missing values found")
    
    print(f"\n📈 Statistical Summary (Numerical):")
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        print(df[numerical_cols].describe())
    
    print(f"\n📊 Value Counts (Categorical):")
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols[:5]:  # Show first 5 categorical columns
        print(f"\n  {col}:")
        print(df[col].value_counts().head(10))


def standardize_column_names(df):
    """
    Standardize column names to match expected format
    
    Args:
        df: DataFrame with potentially different column names
        
    Returns:
        pd.DataFrame: DataFrame with standardized column names
    """
    df_clean = df.copy()
    
    # Common column name mappings
    column_mapping = {
        # Age variations
        'age': 'Age',
        'Age (years)': 'Age',
        
        # Gender variations
        'gender': 'Gender',
        'sex': 'Gender',
        
        # Screen time variations
        'daily_screen_time': 'Daily_Screen_Time(hrs)',
        'screen_time': 'Daily_Screen_Time(hrs)',
        'Daily Screen Time': 'Daily_Screen_Time(hrs)',
        'daily_screen_time(hrs)': 'Daily_Screen_Time(hrs)',
        
        # Sleep quality variations
        'sleep_quality': 'Sleep_Quality(1-10)',
        'sleep_quality(1-10)': 'Sleep_Quality(1-10)',
        'Sleep Quality': 'Sleep_Quality(1-10)',
        
        # Stress level variations
        'stress_level': 'Stress_Level(1-10)',
        'stress_level(1-10)': 'Stress_Level(1-10)',
        'Stress Level': 'Stress_Level(1-10)',
        
        # Days without social media
        'days_without_social_media': 'Days_Without_Social_Media',
        'Days Without Social Media': 'Days_Without_Social_Media',
        
        # Exercise frequency
        'exercise_frequency': 'Exercise_Frequency(week)',
        'exercise_frequency(week)': 'Exercise_Frequency(week)',
        'Exercise Frequency': 'Exercise_Frequency(week)',
        
        # Social media platform
        'social_media_platform': 'Social_Media_Platform',
        'Social Media Platform': 'Social_Media_Platform',
        'platform': 'Social_Media_Platform',
        
        # Happiness index
        'happiness_index': 'Happiness_Index(1-10)',
        'happiness_index(1-10)': 'Happiness_Index(1-10)',
        'Happiness Index': 'Happiness_Index(1-10)',
        'happiness': 'Happiness_Index(1-10)',
    }
    
    # Apply mapping
    df_clean.rename(columns=column_mapping, inplace=True)
    
    return df_clean


def create_happiness_index_if_missing(df):
    """
    Create synthetic Happiness Index if not present in dataset
    Based on mental health related variables
    
    Args:
        df: DataFrame
        
    Returns:
        pd.DataFrame: DataFrame with Happiness_Index column
    """
    if TARGET_COLUMN in df.columns:
        print(f"✓ {TARGET_COLUMN} already exists in dataset")
        return df
    
    print(f"\n⚠ {TARGET_COLUMN} not found. Creating synthetic Happiness Index...")
    
    # Formula: Higher sleep quality, lower stress, more exercise = higher happiness
    # Normalize to 0-10 scale
    
    happiness_score = 5.0  # Base score
    
    # Add contributions from available features
    if 'Sleep_Quality(1-10)' in df.columns:
        happiness_score += (df['Sleep_Quality(1-10)'] - 5) * 0.3
        print("  + Using Sleep Quality")
    
    if 'Stress_Level(1-10)' in df.columns:
        happiness_score -= (df['Stress_Level(1-10)'] - 5) * 0.3
        print("  + Using Stress Level (inverse)")
    
    if 'Exercise_Frequency(week)' in df.columns:
        happiness_score += (df['Exercise_Frequency(week)'] - 3) * 0.2
        print("  + Using Exercise Frequency")
    
    if 'Days_Without_Social_Media' in df.columns:
        happiness_score += (df['Days_Without_Social_Media'] - 2) * 0.1
        print("  + Using Days Without Social Media")
    
    # Clip to 0-10 range
    happiness_score = np.clip(happiness_score, 0, 10)
    
    df[TARGET_COLUMN] = happiness_score
    
    print(f"✓ Synthetic Happiness Index created (range: {happiness_score.min():.2f} - {happiness_score.max():.2f})")
    
    return df


def handle_missing_values(df):
    """
    Handle missing values in the dataset
    
    Args:
        df: DataFrame with potential missing values
        
    Returns:
        pd.DataFrame: DataFrame with missing values handled
    """
    df_clean = df.copy()
    
    print(f"\n{'='*60}")
    print("HANDLING MISSING VALUES")
    print(f"{'='*60}")
    
    # Check missing values
    missing = df_clean.isnull().sum()
    missing_cols = missing[missing > 0]
    
    if len(missing_cols) == 0:
        print("✓ No missing values found")
        return df_clean
    
    print(f"\nFound missing values in {len(missing_cols)} columns:")
    for col, count in missing_cols.items():
        pct = (count / len(df_clean)) * 100
        print(f"  {col}: {count} ({pct:.2f}%)")
    
    # Handle numerical columns
    for col in NUMERICAL_FEATURES:
        if col in df_clean.columns and df_clean[col].isnull().any():
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            print(f"  ✓ Filled {col} with median: {median_val:.2f}")
    
    # Handle categorical columns
    for col in CATEGORICAL_FEATURES:
        if col in df_clean.columns and df_clean[col].isnull().any():
            mode_val = df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else "Unknown"
            df_clean[col].fillna(mode_val, inplace=True)
            print(f"  ✓ Filled {col} with mode: {mode_val}")
    
    # Handle any remaining missing values
    remaining_missing = df_clean.isnull().sum().sum()
    if remaining_missing > 0:
        print(f"\n⚠ Warning: {remaining_missing} missing values still remain. Dropping rows...")
        df_clean = df_clean.dropna()
        print(f"  Remaining rows: {len(df_clean)}")
    
    return df_clean


def merge_datasets(df1, df2):
    """
    Merge two datasets, handling conflicts and duplicates
    
    Args:
        df1: First DataFrame
        df2: Second DataFrame
        
    Returns:
        pd.DataFrame: Merged DataFrame
    """
    print(f"\n{'='*60}")
    print("MERGING DATASETS")
    print(f"{'='*60}")
    
    # Standardize column names
    df1_clean = standardize_column_names(df1)
    df2_clean = standardize_column_names(df2)
    
    print(f"\nDataset 1 shape: {df1_clean.shape}")
    print(f"Dataset 1 columns: {list(df1_clean.columns)}")
    
    print(f"\nDataset 2 shape: {df2_clean.shape}")
    print(f"Dataset 2 columns: {list(df2_clean.columns)}")
    
    # Find common columns
    common_cols = set(df1_clean.columns) & set(df2_clean.columns)
    print(f"\n✓ Common columns: {len(common_cols)}")
    print(f"  {sorted(common_cols)}")
    
    # Merge on common columns
    # Use outer join to keep all data
    df_merged = pd.concat([df1_clean, df2_clean], ignore_index=True, sort=False)
    
    print(f"\n✓ Merged dataset shape: {df_merged.shape}")
    
    # Check for duplicates
    if 'User_ID' in df_merged.columns:
        duplicates = df_merged.duplicated(subset=['User_ID']).sum()
        if duplicates > 0:
            print(f"\n⚠ Found {duplicates} duplicate User_IDs. Removing duplicates...")
            df_merged = df_merged.drop_duplicates(subset=['User_ID'], keep='first')
            print(f"  Remaining rows: {len(df_merged)}")
    else:
        # Check for complete row duplicates
        duplicates = df_merged.duplicated().sum()
        if duplicates > 0:
            print(f"\n⚠ Found {duplicates} duplicate rows. Removing duplicates...")
            df_merged = df_merged.drop_duplicates(keep='first')
            print(f"  Remaining rows: {len(df_merged)}")
    
    return df_merged


def prepare_data(use_kaggle=True, save_processed=True):
    """
    Main function to prepare data: download, load, merge, and clean
    
    Args:
        use_kaggle: Whether to download from Kaggle (default: True)
        save_processed: Whether to save processed dataset (default: True)
        
    Returns:
        pd.DataFrame: Prepared dataset
    """
    print("\n" + "="*60)
    print("DATA PREPARATION PIPELINE")
    print("="*60)
    
    datasets = []
    
    # Try to download from Kaggle
    if use_kaggle:
        kaggle_paths = download_kaggle_datasets()
        if kaggle_paths:
            for i, path in enumerate(kaggle_paths, 1):
                df = load_dataset_from_path(path)
                if df is not None:
                    explore_dataset(df, f"Kaggle Dataset {i}")
                    datasets.append(df)
    
    # Load all local datasets as fallback or additional source
    local_datasets = load_local_datasets()
    if len(local_datasets) > 0:
        for i, local_df in enumerate(local_datasets, 1):
            explore_dataset(local_df, f"Local Dataset {i}")
            datasets.append(local_df)
    
    if len(datasets) == 0:
        raise FileNotFoundError(
            "No datasets found! Please ensure:\n"
            "1. Kaggle datasets are accessible, OR\n"
            "2. Local dataset exists at data/raw/Mental_Health_and_Social_Media_Balance_Dataset.csv"
        )
    
    # Merge datasets if multiple
    if len(datasets) == 1:
        df = datasets[0]
        print("\n✓ Using single dataset")
    else:
        df = datasets[0]
        for i, df_next in enumerate(datasets[1:], 2):
            df = merge_datasets(df, df_next)
    
    # Standardize column names
    df = standardize_column_names(df)
    
    # Create Happiness Index if missing
    df = create_happiness_index_if_missing(df)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Final exploration
    print(f"\n{'='*60}")
    print("FINAL DATASET SUMMARY")
    print(f"{'='*60}")
    explore_dataset(df, "Final Merged Dataset")
    
    # Save processed dataset
    if save_processed:
        output_path = PROCESSED_DATA_DIR / "merged_data.csv"
        df.to_csv(output_path, index=False)
        print(f"\n✓ Processed dataset saved to: {output_path}")
    
    return df


if __name__ == "__main__":
    # Run data preparation
    df = prepare_data(use_kaggle=False, save_processed=True)  # Set use_kaggle=True to download from Kaggle
    print(f"\n✅ Data preparation completed!")
    print(f"Final dataset shape: {df.shape}")

