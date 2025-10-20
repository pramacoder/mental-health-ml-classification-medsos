"""
Configuration module for Mental Health Prediction System
"""
from pathlib import Path
import os

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Data configuration
RAW_DATA_FILE = "Mental_Health_and_Social_Media_Balance_Dataset.csv"
DATASET_PATH = RAW_DATA_DIR / RAW_DATA_FILE

# Model configuration
MODEL_FILE = "pipeline.joblib"
LABEL_MAPPING_FILE = "label_mapping.json"
MODEL_PATH = MODELS_DIR / MODEL_FILE
LABEL_MAPPING_PATH = MODELS_DIR / LABEL_MAPPING_FILE

# Feature configuration
NUMERICAL_FEATURES = [
    "Age",
    "Daily_Screen_Time(hrs)", 
    "Sleep_Quality(1-10)",
    "Stress_Level(1-10)",
    "Days_Without_Social_Media",
    "Exercise_Frequency(week)",
    "Happiness_Index(1-10)"
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Social_Media_Platform"
]

TARGET_COLUMN = "Happiness_Index(1-10)"

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

# Random Forest parameters
RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

# Grid search parameters (optional)
GRID_SEARCH_PARAMS = {
    "clf__n_estimators": [200, 300, 400],
    "clf__max_depth": [None, 10, 20],
    "clf__min_samples_split": [2, 5, 10]
}

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
