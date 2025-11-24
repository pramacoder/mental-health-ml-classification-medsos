"""
Training script for Mental Health Prediction System using Random Forest
"""
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    accuracy_score,
    f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from config import (
    DATASET_PATH, MODEL_PATH, LABEL_MAPPING_PATH, 
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN,
    RF_PARAMS, GRID_SEARCH_PARAMS, RANDOM_STATE, TEST_SIZE
)
from features import (
    build_preprocessor, handle_missing_values, 
    encode_target_variable, create_balanced_dataset,
    get_feature_names, save_preprocessor
)


def load_and_prepare_data():
    """
    Load and prepare the dataset
    
    Returns:
        tuple: (X, y, label_mapping)
    """
    print("Loading dataset...")
    
    # Load dataset
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")
    
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Handle missing values
    df_clean = handle_missing_values(df)
    
    # Select features and target
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X = df_clean[feature_cols].copy()
    y = df_clean[TARGET_COLUMN].copy()
    
    print(f"Features: {feature_cols}")
    print(f"Target column: {TARGET_COLUMN}")
    
    # Encode target variable
    y_encoded, label_mapping = encode_target_variable(y)
    
    print(f"Target classes: {list(label_mapping.keys())}")
    print(f"Class distribution:\n{y_encoded.value_counts()}")
    
    return X, y_encoded, label_mapping


def create_model_pipeline():
    """
    Create model pipeline with preprocessing and Random Forest
    
    Returns:
        Pipeline: Model pipeline
    """
    # Build preprocessor
    preprocessor = build_preprocessor()
    
    # Create pipeline
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("clf", RandomForestClassifier(**RF_PARAMS))
    ])
    
    return pipeline


def train_model(X, y, use_grid_search=False):
    """
    Train the Random Forest model
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target variable
        use_grid_search (bool): Whether to use grid search for hyperparameter tuning
        
    Returns:
        Pipeline: Trained model pipeline
    """
    print("Training model...")
    
    # Create pipeline
    pipeline = create_model_pipeline()
    
    if use_grid_search:
        print("Using Grid Search for hyperparameter tuning...")
        grid_search = GridSearchCV(
            pipeline, 
            GRID_SEARCH_PARAMS, 
            cv=5, 
            scoring="f1_weighted", 
            n_jobs=-1,
            verbose=1
        )
        grid_search.fit(X, y)
        model = grid_search.best_estimator_
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    else:
        model = pipeline.fit(X, y)
    
    return model


def evaluate_model(model, X_test, y_test, label_mapping):
    """
    Evaluate the trained model
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        label_mapping: Label mapping dictionary
        
    Returns:
        dict: Evaluation metrics
    """
    print("Evaluating model...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    
    # ROC AUC (for multiclass)
    try:
        if len(np.unique(y_test)) > 2:
            roc_auc = roc_auc_score(y_test, y_prob, multi_class="ovo", average="weighted")
        else:
            roc_auc = roc_auc_score(y_test, y_prob[:, 1])
    except:
        roc_auc = None
    
    # Classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    
    metrics = {
        "accuracy": accuracy,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "classification_report": report
    }
    
    # Print results
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    if roc_auc:
        print(f"ROC AUC: {roc_auc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return metrics


def plot_confusion_matrix(y_test, y_pred, label_mapping, save_path=None):
    """
    Plot confusion matrix
    
    Args:
        y_test: True labels
        y_pred: Predicted labels
        label_mapping: Label mapping dictionary
        save_path: Path to save the plot
    """
    # Create reverse mapping for labels
    reverse_mapping = {v: k for k, v in label_mapping.items()}
    
    # Get unique labels
    unique_labels = sorted(np.unique(np.concatenate([y_test, y_pred])))
    label_names = [reverse_mapping.get(label, str(label)) for label in unique_labels]
    
    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=unique_labels)
    
    # Plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=label_names, yticklabels=label_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def plot_feature_importance(model, feature_names, save_path=None, top_n=10):
    """
    Plot feature importance
    
    Args:
        model: Trained model
        feature_names: Feature names
        save_path: Path to save the plot
        top_n: Number of top features to show
    """
    # Get feature importance
    if hasattr(model.named_steps['clf'], 'feature_importances_'):
        importance = model.named_steps['clf'].feature_importances_
        
        # Create feature importance dataframe
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        # Plot top features
        plt.figure(figsize=(10, 6))
        top_features = feature_importance_df.head(top_n)
        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title(f"Top {top_n} Feature Importance")
        plt.xlabel("Importance")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Feature importance plot saved to {save_path}")
        
        plt.show()
        
        return feature_importance_df
    else:
        print("Model does not support feature importance")
        return None


def save_model_and_artifacts(model, label_mapping, metrics):
    """
    Save model and related artifacts
    
    Args:
        model: Trained model
        label_mapping: Label mapping dictionary
        metrics: Evaluation metrics
    """
    print("Saving model and artifacts...")
    
    # Save model
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    
    # Save label mapping
    with open(LABEL_MAPPING_PATH, "w") as f:
        json.dump(label_mapping, f, indent=2)
    print(f"Label mapping saved to {LABEL_MAPPING_PATH}")
    
    # Save metrics
    metrics_path = Path("reports/metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(f"Model Training Report - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"F1 Score: {metrics['f1_score']:.4f}\n")
        if metrics['roc_auc']:
            f.write(f"ROC AUC: {metrics['roc_auc']:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(
            y_test, y_pred, 
            target_names=[str(k) for k in label_mapping.keys()]
        ))
    
    print(f"Metrics saved to {metrics_path}")


def main():
    """
    Main training function
    """
    print("Mental Health Prediction System - Training")
    print("=" * 50)
    
    try:
        # Load and prepare data
        X, y, label_mapping = load_and_prepare_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")
        
        # Train model
        model = train_model(X_train, y_train, use_grid_search=False)
        
        # Evaluate model
        metrics = evaluate_model(model, X_test, y_test, label_mapping)
        
        # Get feature names
        feature_names = get_feature_names(
            model.named_steps['preprocessor'], 
            NUMERICAL_FEATURES + CATEGORICAL_FEATURES
        )
        
        # Plot confusion matrix
        plot_confusion_matrix(
            y_test, model.predict(X_test), label_mapping,
            save_path="reports/figures/confusion_matrix.png"
        )
        
        # Plot feature importance
        plot_feature_importance(
            model, feature_names,
            save_path="reports/figures/feature_importance.png"
        )
        
        # Save model and artifacts
        save_model_and_artifacts(model, label_mapping, metrics)
        
        print("\nTraining completed successfully!")
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        raise


if __name__ == "__main__":
    main()
