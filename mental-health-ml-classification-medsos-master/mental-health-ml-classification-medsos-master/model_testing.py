"""
Comprehensive Model Testing Script for Mental Health Prediction System
This script checks for overfitting, model performance, and various metrics
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    accuracy_score, f1_score, precision_score, recall_score
)
from sklearn.model_selection import cross_val_score, learning_curve, validation_curve
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(str(Path.cwd() / "src"))
from config import DATASET_PATH, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN

def load_model_and_data():
    """Load the trained model and dataset"""
    print("[LOADING] LOADING MODEL AND DATA")
    print("=" * 50)
    
    # Load model
    model_path = Path("models/pipeline.joblib")
    if not model_path.exists():
        print("[ERROR] Model not found! Please train the model first.")
        return None, None, None, None
    
    model = joblib.load(model_path)
    print("[SUCCESS] Model loaded successfully")
    
    # Load label mapping
    label_mapping_path = Path("models/label_mapping.json")
    if label_mapping_path.exists():
        with open(label_mapping_path, "r") as f:
            label_mapping = json.load(f)
        print(f"[SUCCESS] Label mapping loaded: {label_mapping}")
    else:
        label_mapping = None
        print("[WARNING] Label mapping not found")
    
    # Load dataset
    df = pd.read_csv(DATASET_PATH)
    print(f"[SUCCESS] Dataset loaded: {df.shape}")
    
    # Prepare features and target
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]
    
    print(f"[INFO] Features: {X.shape[1]}")
    print(f"[INFO] Samples: {X.shape[0]}")
    print(f"[INFO] Target classes: {sorted(y.unique())}")
    
    return model, X, y, label_mapping

def check_overfitting(model, X, y):
    """Check for overfitting using train/test split and cross-validation"""
    print("\n🔍 OVERFITTING DETECTION")
    print("=" * 50)
    
    from sklearn.model_selection import train_test_split
    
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
    
    print(f"📊 Training Accuracy: {train_accuracy:.4f}")
    print(f"📊 Test Accuracy: {test_accuracy:.4f}")
    print(f"📊 Accuracy Gap: {train_accuracy - test_accuracy:.4f}")
    print(f"📊 Training F1: {train_f1:.4f}")
    print(f"📊 Test F1: {test_f1:.4f}")
    print(f"📊 F1 Gap: {train_f1 - test_f1:.4f}")
    
    # Overfitting assessment
    accuracy_gap = train_accuracy - test_accuracy
    f1_gap = train_f1 - test_f1
    
    print(f"\n🎯 OVERFITTING ASSESSMENT:")
    if accuracy_gap < 0.05:
        print("✅ No significant overfitting detected (accuracy gap < 5%)")
    elif accuracy_gap < 0.10:
        print("⚠️ Mild overfitting detected (accuracy gap 5-10%)")
    else:
        print("❌ Significant overfitting detected (accuracy gap > 10%)")
    
    if f1_gap < 0.05:
        print("✅ No significant overfitting in F1 score")
    elif f1_gap < 0.10:
        print("⚠️ Mild overfitting in F1 score")
    else:
        print("❌ Significant overfitting in F1 score")
    
    return X_train, X_test, y_train, y_test

def cross_validation_analysis(model, X, y):
    """Perform cross-validation analysis"""
    print("\n🔄 CROSS-VALIDATION ANALYSIS")
    print("=" * 50)
    
    # Cross-validation scores
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    cv_f1_scores = cross_val_score(model, X, y, cv=5, scoring='f1_weighted')
    
    print(f"📊 CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print(f"📊 CV F1 Score: {cv_f1_scores.mean():.4f} (+/- {cv_f1_scores.std() * 2:.4f})")
    print(f"📊 CV Scores Range: {cv_scores.min():.4f} - {cv_scores.max():.4f}")
    
    # Stability assessment
    cv_std = cv_scores.std()
    if cv_std < 0.02:
        print("✅ Model is very stable (CV std < 2%)")
    elif cv_std < 0.05:
        print("⚠️ Model is moderately stable (CV std 2-5%)")
    else:
        print("❌ Model is unstable (CV std > 5%)")
    
    return cv_scores, cv_f1_scores

def learning_curve_analysis(model, X, y):
    """Generate learning curves to detect overfitting"""
    print("\n📈 LEARNING CURVE ANALYSIS")
    print("=" * 50)
    
    from sklearn.model_selection import learning_curve
    
    # Generate learning curve data
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='accuracy'
    )
    
    # Calculate means and standard deviations
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    # Plot learning curves
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
    plt.xlabel('Training Set Size')
    plt.ylabel('Accuracy Score')
    plt.title('Learning Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Gap analysis
    plt.subplot(2, 2, 2)
    gap = train_mean - val_mean
    plt.plot(train_sizes, gap, 'o-', color='green', label='Training - Validation Gap')
    plt.axhline(y=0.05, color='red', linestyle='--', label='Overfitting Threshold (5%)')
    plt.xlabel('Training Set Size')
    plt.ylabel('Accuracy Gap')
    plt.title('Overfitting Detection')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Final gap assessment
    final_gap = gap[-1]
    print(f"📊 Final Training-Validation Gap: {final_gap:.4f}")
    
    if final_gap < 0.05:
        print("✅ No overfitting detected in learning curve")
    elif final_gap < 0.10:
        print("⚠️ Mild overfitting detected in learning curve")
    else:
        print("❌ Significant overfitting detected in learning curve")
    
    plt.tight_layout()
    plt.savefig('reports/figures/learning_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return train_sizes, train_mean, val_mean, gap

def feature_importance_analysis(model, X):
    """Analyze feature importance"""
    print("\n⭐ FEATURE IMPORTANCE ANALYSIS")
    print("=" * 50)
    
    # Get feature importance
    if hasattr(model.named_steps['clf'], 'feature_importances_'):
        importances = model.named_steps['clf'].feature_importances_
        
        # Get feature names
        feature_names = []
        for name, transformer, features in model.named_steps['preprocessor'].transformers_:
            if name == 'num':
                feature_names.extend(features)
            elif name == 'cat':
                if hasattr(transformer, 'named_steps') and 'onehot' in transformer.named_steps:
                    onehot_features = transformer.named_steps['onehot'].get_feature_names_out(features)
                    feature_names.extend(onehot_features)
        
        # Create importance dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print("📊 Top 10 Most Important Features:")
        for i, (_, row) in enumerate(importance_df.head(10).iterrows()):
            print(f"{i+1:2d}. {row['feature']:30s} {row['importance']:.4f}")
        
        # Plot feature importance
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(15)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title('Top 15 Feature Importances')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('reports/figures/feature_importance_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return importance_df
    else:
        print("❌ Model does not support feature importance")
        return None

def model_performance_report(model, X, y, label_mapping):
    """Generate comprehensive performance report"""
    print("\n📊 COMPREHENSIVE PERFORMANCE REPORT")
    print("=" * 50)
    
    from sklearn.model_selection import train_test_split
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Fit and predict
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Calculate all metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"📈 Accuracy:  {accuracy:.4f}")
    print(f"📈 Precision: {precision:.4f}")
    print(f"📈 Recall:    {recall:.4f}")
    print(f"📈 F1 Score:  {f1:.4f}")
    
    # ROC AUC (if binary or multi-class)
    try:
        y_prob = model.predict_proba(X_test)
        if len(np.unique(y)) == 2:
            roc_auc = roc_auc_score(y_test, y_prob[:, 1])
        else:
            roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovo', average='weighted')
        print(f"📈 ROC AUC:   {roc_auc:.4f}")
    except:
        print("📈 ROC AUC:   Not available")
    
    # Classification report
    print(f"\n📋 CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred, digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('reports/figures/confusion_matrix_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm
    }

def main():
    """Main testing function"""
    print("[TESTING] COMPREHENSIVE MODEL TESTING")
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
    
    # 3. Learning curve analysis
    train_sizes, train_mean, val_mean, gap = learning_curve_analysis(model, X, y)
    
    # 4. Feature importance analysis
    importance_df = feature_importance_analysis(model, X)
    
    # 5. Comprehensive performance report
    performance = model_performance_report(model, X, y, label_mapping)
    
    # Final assessment
    print("\n🎯 FINAL MODEL ASSESSMENT")
    print("=" * 50)
    
    accuracy_gap = train_mean[-1] - val_mean[-1]
    cv_std = cv_scores.std()
    
    print(f"📊 Training-Validation Gap: {accuracy_gap:.4f}")
    print(f"📊 Cross-Validation Std: {cv_std:.4f}")
    print(f"📊 Test Accuracy: {performance['accuracy']:.4f}")
    print(f"📊 Test F1 Score: {performance['f1']:.4f}")
    
    # Overall assessment
    if accuracy_gap < 0.05 and cv_std < 0.05 and performance['accuracy'] > 0.8:
        print("\n✅ EXCELLENT: Model is well-generalized and performs well")
    elif accuracy_gap < 0.10 and cv_std < 0.10 and performance['accuracy'] > 0.7:
        print("\n✅ GOOD: Model is reasonably well-generalized")
    elif accuracy_gap < 0.15 and performance['accuracy'] > 0.6:
        print("\n⚠️ FAIR: Model has some overfitting but is usable")
    else:
        print("\n❌ POOR: Model has significant overfitting or poor performance")
    
    print("\n🎉 Model testing completed!")
    print("📁 Results saved to reports/figures/")

if __name__ == "__main__":
    main()
