"""
Simple Model Testing Script - No Unicode characters
Tests for overfitting and model performance
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(str(Path.cwd() / "src"))
from config import DATASET_PATH, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN

def load_model_and_data():
    """Load the trained model and dataset"""
    print("LOADING MODEL AND DATA")
    print("=" * 50)
    
    # Load model
    model_path = Path("models/pipeline.joblib")
    if not model_path.exists():
        print("ERROR: Model not found! Please train the model first.")
        return None, None, None, None
    
    model = joblib.load(model_path)
    print("SUCCESS: Model loaded successfully")
    
    # Load label mapping
    label_mapping_path = Path("models/label_mapping.json")
    if label_mapping_path.exists():
        with open(label_mapping_path, "r") as f:
            label_mapping = json.load(f)
        print(f"SUCCESS: Label mapping loaded: {label_mapping}")
    else:
        label_mapping = None
        print("WARNING: Label mapping not found")
    
    # Load dataset
    df = pd.read_csv(DATASET_PATH)
    print(f"SUCCESS: Dataset loaded: {df.shape}")
    
    # Prepare features and target
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]
    
    print(f"INFO: Features: {X.shape[1]}")
    print(f"INFO: Samples: {X.shape[0]}")
    print(f"INFO: Target classes: {sorted(y.unique())}")
    
    return model, X, y, label_mapping

def check_overfitting(model, X, y):
    """Check for overfitting using train/test split"""
    print("\nOVERFITTING DETECTION")
    print("=" * 50)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit model on training data
    model.fit(X_train, y_train)
    
    # Get predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    train_f1 = f1_score(y_train, y_train_pred, average='weighted')
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Accuracy Gap: {train_accuracy - test_accuracy:.4f}")
    print(f"Training F1: {train_f1:.4f}")
    print(f"Test F1: {test_f1:.4f}")
    print(f"F1 Gap: {train_f1 - test_f1:.4f}")
    
    # Overfitting assessment
    accuracy_gap = train_accuracy - test_accuracy
    f1_gap = train_f1 - test_f1
    
    print(f"\nOVERFITTING ASSESSMENT:")
    if accuracy_gap < 0.05:
        print("GOOD: No significant overfitting detected (accuracy gap < 5%)")
    elif accuracy_gap < 0.10:
        print("WARNING: Mild overfitting detected (accuracy gap 5-10%)")
    else:
        print("ERROR: Significant overfitting detected (accuracy gap > 10%)")
    
    if f1_gap < 0.05:
        print("GOOD: No significant overfitting in F1 score")
    elif f1_gap < 0.10:
        print("WARNING: Mild overfitting in F1 score")
    else:
        print("ERROR: Significant overfitting in F1 score")
    
    return X_train, X_test, y_train, y_test

def cross_validation_analysis(model, X, y):
    """Perform cross-validation analysis"""
    print("\nCROSS-VALIDATION ANALYSIS")
    print("=" * 50)
    
    # Cross-validation scores
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    cv_f1_scores = cross_val_score(model, X, y, cv=5, scoring='f1_weighted')
    
    print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print(f"CV F1 Score: {cv_f1_scores.mean():.4f} (+/- {cv_f1_scores.std() * 2:.4f})")
    print(f"CV Scores Range: {cv_scores.min():.4f} - {cv_scores.max():.4f}")
    
    # Stability assessment
    cv_std = cv_scores.std()
    if cv_std < 0.02:
        print("GOOD: Model is very stable (CV std < 2%)")
    elif cv_std < 0.05:
        print("WARNING: Model is moderately stable (CV std 2-5%)")
    else:
        print("ERROR: Model is unstable (CV std > 5%)")
    
    return cv_scores, cv_f1_scores

def model_performance_report(model, X, y):
    """Generate comprehensive performance report"""
    print("\nPERFORMANCE REPORT")
    print("=" * 50)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit and predict
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test F1 Score: {f1:.4f}")
    
    # Classification report
    print(f"\nCLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred, digits=4))
    
    return {
        'accuracy': accuracy,
        'f1': f1
    }

def main():
    """Main testing function"""
    print("COMPREHENSIVE MODEL TESTING")
    print("=" * 60)
    print("This script will check for overfitting and model performance")
    print("=" * 60)
    
    # Load model and data
    model, X, y, label_mapping = load_model_and_data()
    if model is None:
        return
    
    # 1. Overfitting detection
    X_train, X_test, y_train, y_test = check_overfitting(model, X, y)
    
    # 2. Cross-validation analysis
    cv_scores, cv_f1_scores = cross_validation_analysis(model, X, y)
    
    # 3. Performance report
    performance = model_performance_report(model, X, y)
    
    # Final assessment
    print("\nFINAL MODEL ASSESSMENT")
    print("=" * 50)
    
    # Get overfitting metrics from training
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    accuracy_gap = train_acc - test_acc
    cv_std = cv_scores.std()
    
    print(f"Training-Validation Gap: {accuracy_gap:.4f}")
    print(f"Cross-Validation Std: {cv_std:.4f}")
    print(f"Test Accuracy: {performance['accuracy']:.4f}")
    print(f"Test F1 Score: {performance['f1']:.4f}")
    
    # Overall assessment
    if accuracy_gap < 0.05 and cv_std < 0.05 and performance['accuracy'] > 0.8:
        print("\nEXCELLENT: Model is well-generalized and performs well")
    elif accuracy_gap < 0.10 and cv_std < 0.10 and performance['accuracy'] > 0.7:
        print("\nGOOD: Model is reasonably well-generalized")
    elif accuracy_gap < 0.15 and performance['accuracy'] > 0.6:
        print("\nFAIR: Model has some overfitting but is usable")
    else:
        print("\nPOOR: Model has significant overfitting or poor performance")
    
    print("\nModel testing completed!")

if __name__ == "__main__":
    main()
