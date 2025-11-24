"""
Feature preprocessing module for Mental Health Prediction System
"""
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
from pathlib import Path

from config import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN, RANDOM_STATE


def build_preprocessor():
    """
    Build preprocessing pipeline for numerical and categorical features
    
    Returns:
        ColumnTransformer: Preprocessing pipeline
    """
    # Numerical features pipeline
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    # Categorical features pipeline
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    # Combine pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )
    
    return preprocessor


def handle_missing_values(df):
    """
    Handle missing values in the dataset
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with missing values handled
    """
    df_clean = df.copy()
    
    # Check for missing values
    missing_info = df_clean.isnull().sum()
    print("Missing values per column:")
    print(missing_info[missing_info > 0])
    
    # Handle numerical columns
    for col in NUMERICAL_FEATURES:
        if col in df_clean.columns and df_clean[col].isnull().any():
            df_clean[col].fillna(df_clean[col].median(), inplace=True)
    
    # Handle categorical columns
    for col in CATEGORICAL_FEATURES:
        if col in df_clean.columns and df_clean[col].isnull().any():
            df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
    
    return df_clean


def encode_target_variable(y):
    """
    Encode target variable to numerical values
    
    Args:
        y (pd.Series): Target variable
        
    Returns:
        tuple: (encoded_target, label_mapping)
    """
    if y.dtype == "object":
        # Create label mapping
        unique_labels = sorted(y.unique())
        label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
        
        # Encode target
        y_encoded = y.map(label_mapping)
        
        return y_encoded, label_mapping
    else:
        # Already numerical, create reverse mapping
        unique_values = sorted(y.unique())
        label_mapping = {idx: str(val) for idx, val in enumerate(unique_values)}
        
        return y, label_mapping


def create_balanced_dataset(X, y, random_state=RANDOM_STATE):
    """
    Create balanced dataset using SMOTE
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target variable
        random_state (int): Random state for reproducibility
        
    Returns:
        tuple: (X_balanced, y_balanced)
    """
    # Check class distribution
    class_counts = y.value_counts()
    print("Original class distribution:")
    print(class_counts)
    
    # Apply SMOTE if classes are imbalanced
    if len(class_counts) > 1 and class_counts.min() / class_counts.max() < 0.5:
        print("Applying SMOTE for class balancing...")
        
        # For SMOTE to work, we need to ensure all features are numerical
        # This should be called after preprocessing pipeline is applied
        try:
            smote = SMOTE(random_state=random_state)
            X_balanced, y_balanced = smote.fit_resample(X, y)
            
            print("Balanced class distribution:")
            print(pd.Series(y_balanced).value_counts())
            
            return X_balanced, y_balanced
        except Exception as e:
            print(f"SMOTE failed: {str(e)}")
            print("Skipping SMOTE, using original data")
            return X, y
    else:
        print("Classes are relatively balanced, skipping SMOTE")
        return X, y


def get_feature_names(preprocessor, feature_names):
    """
    Get feature names after preprocessing
    
    Args:
        preprocessor: Fitted preprocessor
        feature_names: Original feature names
        
    Returns:
        list: Processed feature names
    """
    feature_names_out = []
    
    # Get numerical feature names
    if len(NUMERICAL_FEATURES) > 0:
        feature_names_out.extend(NUMERICAL_FEATURES)
    
    # Get categorical feature names
    if len(CATEGORICAL_FEATURES) > 0:
        cat_transformer = preprocessor.named_transformers_['cat']
        if hasattr(cat_transformer, 'get_feature_names_out'):
            cat_features = cat_transformer.get_feature_names_out(CATEGORICAL_FEATURES)
            feature_names_out.extend(cat_features)
    
    return feature_names_out


def save_preprocessor(preprocessor, filepath):
    """
    Save preprocessor to file
    
    Args:
        preprocessor: Fitted preprocessor
        filepath (str): Path to save preprocessor
    """
    joblib.dump(preprocessor, filepath)
    print(f"Preprocessor saved to {filepath}")


def load_preprocessor(filepath):
    """
    Load preprocessor from file
    
    Args:
        filepath (str): Path to load preprocessor from
        
    Returns:
        Preprocessor object
    """
    return joblib.load(filepath)
