"""
Dataset download script for Mental Health Prediction System
"""
import kagglehub
from pathlib import Path
import sys

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from config import RAW_DATA_DIR, RAW_DATA_FILE


def download_dataset():
    """
    Download the Mental Health and Social Media Balance Dataset from Kaggle
    """
    print("Downloading Mental Health and Social Media Balance Dataset...")
    print("=" * 60)
    
    try:
        # Download dataset using kagglehub
        dataset_path = kagglehub.dataset_download("prince7489/mental-health-and-social-media-balance-dataset")
        print(f"Dataset downloaded to: {dataset_path}")
        
        # Find the CSV file in the downloaded directory
        csv_files = list(Path(dataset_path).glob("*.csv"))
        
        if csv_files:
            # Use the first CSV file found
            source_file = csv_files[0]
            target_file = RAW_DATA_DIR / RAW_DATA_FILE
            
            # Copy to our data directory
            import shutil
            shutil.copy2(source_file, target_file)
            
            print(f"Dataset copied to: {target_file}")
            print(f"File size: {target_file.stat().st_size / 1024**2:.2f} MB")
            
            # Verify the file
            import pandas as pd
            df = pd.read_csv(target_file)
            print(f"Dataset shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            
            print("\n[SUCCESS] Dataset download completed successfully!")
            
        else:
            print("[ERROR] No CSV files found in the downloaded dataset")
            
    except Exception as e:
        print(f"[ERROR] Error downloading dataset: {str(e)}")
        print("\nPlease ensure you have:")
        print("1. Installed kagglehub: pip install kagglehub")
        print("2. Valid internet connection")
        print("3. Proper permissions to write to the data directory")


if __name__ == "__main__":
    download_dataset()
