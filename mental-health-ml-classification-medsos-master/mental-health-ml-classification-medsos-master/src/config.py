"""
Configuration module for Happiness Index Prediction System (Regression)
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
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_FIGURES_DIR = OUTPUTS_DIR / "figures"
OUTPUTS_MODELS_DIR = OUTPUTS_DIR / "models"

# Data configuration
RAW_DATA_FILE = "Mental_Health_and_Social_Media_Balance_Dataset.csv"
DATASET_PATH = RAW_DATA_DIR / RAW_DATA_FILE
PROCESSED_DATA_FILE = "merged_data.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / PROCESSED_DATA_FILE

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
    "Happiness_Index(1-10)"  # This is the target, will be excluded from features
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Social_Media_Platform"
]

TARGET_COLUMN = "Happiness_Index(1-10)"  # Continuous target for regression

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

# Feature selection parameters
PEARSON_THRESHOLD = 0.3
SPEARMAN_THRESHOLD = 0.3
P_VALUE_THRESHOLD = 0.05

# Regression model parameters
KNN_PARAMS = {
    "n_neighbors": 5,
    "weights": "uniform",
    "metric": "euclidean"
}

LINEAR_REGRESSION_PARAMS = {
    "fit_intercept": True
}

RANDOM_FOREST_REGRESSOR_PARAMS = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

# Grid search parameters
KNN_GRID_PARAMS = {
    "regressor__n_neighbors": [3, 5, 7, 9, 11],
    "regressor__weights": ['uniform', 'distance'],
    "regressor__metric": ['euclidean', 'manhattan']
}

RIDGE_GRID_PARAMS = {
    "regressor__alpha": [0.01, 0.1, 1.0, 10.0]
}

RF_GRID_PARAMS = {
    "regressor__n_estimators": [50, 100, 200, 300],
    "regressor__max_depth": [5, 10, 15, 20, None],
    "regressor__min_samples_split": [2, 5, 10],
    "regressor__min_samples_leaf": [1, 2, 4],
    "regressor__max_features": ['sqrt', 'log2', None]
}

# Create directories if they don't exist
for directory in [
    DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, 
    MODELS_DIR, REPORTS_DIR, FIGURES_DIR,
    OUTPUTS_DIR, OUTPUTS_FIGURES_DIR, OUTPUTS_MODELS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)
