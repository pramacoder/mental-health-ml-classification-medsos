"""
Evaluation script for Mental Health Prediction System
"""
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    accuracy_score, f1_score, precision_score, recall_score
)
from sklearn.model_selection import cross_val_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import MODEL_PATH, LABEL_MAPPING_PATH, DATASET_PATH
from features import load_preprocessor


def load_model_and_mapping():
    """
    Load trained model and label mapping
    
    Returns:
        tuple: (model, label_mapping)
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    
    if not LABEL_MAPPING_PATH.exists():
        raise FileNotFoundError(f"Label mapping not found at {LABEL_MAPPING_PATH}")
    
    model = joblib.load(MODEL_PATH)
    
    with open(LABEL_MAPPING_PATH, "r") as f:
        label_mapping = json.load(f)
    
    return model, label_mapping


def load_test_data():
    """
    Load test data for evaluation
    
    Returns:
        tuple: (X_test, y_test)
    """
    from src.train import load_and_prepare_data
    from sklearn.model_selection import train_test_split
    from config import TEST_SIZE, RANDOM_STATE
    
    # Load full dataset
    X, y, _ = load_and_prepare_data()
    
    # Split data (same as training)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    return X_test, y_test


def calculate_comprehensive_metrics(y_true, y_pred, y_prob, label_mapping):
    """
    Calculate comprehensive evaluation metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities
        label_mapping: Label mapping dictionary
        
    Returns:
        dict: Comprehensive metrics
    """
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
    metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
    metrics['f1_score'] = f1_score(y_true, y_pred, average='weighted')
    
    # Per-class metrics
    metrics['precision_per_class'] = precision_score(y_true, y_pred, average=None)
    metrics['recall_per_class'] = recall_score(y_true, y_pred, average=None)
    metrics['f1_per_class'] = f1_score(y_true, y_pred, average=None)
    
    # ROC AUC
    try:
        if len(np.unique(y_true)) > 2:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob, multi_class='ovo', average='weighted')
        else:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
    except:
        metrics['roc_auc'] = None
    
    # Average Precision
    try:
        if len(np.unique(y_true)) > 2:
            metrics['avg_precision'] = average_precision_score(y_true, y_prob, average='weighted')
        else:
            metrics['avg_precision'] = average_precision_score(y_true, y_prob[:, 1])
    except:
        metrics['avg_precision'] = None
    
    return metrics


def plot_roc_curves(y_true, y_prob, label_mapping, save_path=None):
    """
    Plot ROC curves for multiclass classification
    
    Args:
        y_true: True labels
        y_prob: Prediction probabilities
        label_mapping: Label mapping dictionary
        save_path: Path to save the plot
    """
    n_classes = len(np.unique(y_true))
    
    if n_classes == 2:
        # Binary classification
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")
        
    else:
        # Multiclass classification
        plt.figure(figsize=(10, 8))
        
        # Plot ROC curve for each class
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_true == i, y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            
            class_name = list(label_mapping.keys())[i]
            plt.plot(fpr, tpr, lw=2, 
                    label=f'{class_name} (AUC = {roc_auc:.2f})')
        
        # Plot micro-average ROC curve
        fpr_micro, tpr_micro, _ = roc_curve(y_true.ravel(), y_prob.ravel())
        roc_auc_micro = auc(fpr_micro, tpr_micro)
        plt.plot(fpr_micro, tpr_micro, color='deeppink', linestyle=':', lw=2,
                label=f'Micro-average (AUC = {roc_auc_micro:.2f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Multiclass')
        plt.legend(loc="lower right")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"ROC curves saved to {save_path}")
    
    plt.show()


def plot_precision_recall_curves(y_true, y_prob, label_mapping, save_path=None):
    """
    Plot Precision-Recall curves
    
    Args:
        y_true: True labels
        y_prob: Prediction probabilities
        label_mapping: Label mapping dictionary
        save_path: Path to save the plot
    """
    n_classes = len(np.unique(y_true))
    
    plt.figure(figsize=(10, 8))
    
    if n_classes == 2:
        # Binary classification
        precision, recall, _ = precision_recall_curve(y_true, y_prob[:, 1])
        avg_precision = average_precision_score(y_true, y_prob[:, 1])
        
        plt.plot(recall, precision, lw=2, 
                label=f'AP = {avg_precision:.2f}')
        
    else:
        # Multiclass classification
        for i in range(n_classes):
            precision, recall, _ = precision_recall_curve(y_true == i, y_prob[:, i])
            avg_precision = average_precision_score(y_true == i, y_prob[:, i])
            
            class_name = list(label_mapping.keys())[i]
            plt.plot(recall, precision, lw=2,
                    label=f'{class_name} (AP = {avg_precision:.2f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend(loc="lower left")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Precision-Recall curves saved to {save_path}")
    
    plt.show()


def plot_class_distribution(y_true, y_pred, label_mapping, save_path=None):
    """
    Plot class distribution comparison
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        label_mapping: Label mapping dictionary
        save_path: Path to save the plot
    """
    # Create reverse mapping
    reverse_mapping = {v: k for k, v in label_mapping.items()}
    
    # Get class names
    unique_labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
    class_names = [reverse_mapping.get(label, str(label)) for label in unique_labels]
    
    # Count distributions
    true_counts = [np.sum(y_true == label) for label in unique_labels]
    pred_counts = [np.sum(y_pred == label) for label in unique_labels]
    
    # Create plot
    x = np.arange(len(class_names))
    width = 0.35
    
    plt.figure(figsize=(12, 6))
    plt.bar(x - width/2, true_counts, width, label='True', alpha=0.8)
    plt.bar(x + width/2, pred_counts, width, label='Predicted', alpha=0.8)
    
    plt.xlabel('Classes')
    plt.ylabel('Count')
    plt.title('Class Distribution Comparison')
    plt.xticks(x, class_names, rotation=45)
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Class distribution plot saved to {save_path}")
    
    plt.show()


def generate_evaluation_report(metrics, save_path=None):
    """
    Generate comprehensive evaluation report
    
    Args:
        metrics: Evaluation metrics dictionary
        save_path: Path to save the report
    """
    report = []
    report.append("Mental Health Prediction System - Evaluation Report")
    report.append("=" * 60)
    report.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # Overall metrics
    report.append("OVERALL METRICS")
    report.append("-" * 20)
    report.append(f"Accuracy: {metrics['accuracy']:.4f}")
    report.append(f"Precision: {metrics['precision']:.4f}")
    report.append(f"Recall: {metrics['recall']:.4f}")
    report.append(f"F1-Score: {metrics['f1_score']:.4f}")
    if metrics['roc_auc']:
        report.append(f"ROC AUC: {metrics['roc_auc']:.4f}")
    if metrics['avg_precision']:
        report.append(f"Average Precision: {metrics['avg_precision']:.4f}")
    report.append("")
    
    # Per-class metrics
    report.append("PER-CLASS METRICS")
    report.append("-" * 20)
    for i, (precision, recall, f1) in enumerate(zip(
        metrics['precision_per_class'], 
        metrics['recall_per_class'], 
        metrics['f1_per_class']
    )):
        report.append(f"Class {i}:")
        report.append(f"  Precision: {precision:.4f}")
        report.append(f"  Recall: {recall:.4f}")
        report.append(f"  F1-Score: {f1:.4f}")
        report.append("")
    
    # Model interpretation
    report.append("MODEL INTERPRETATION")
    report.append("-" * 20)
    if metrics['accuracy'] >= 0.8:
        report.append("✓ Model shows good overall performance")
    elif metrics['accuracy'] >= 0.7:
        report.append("⚠ Model shows moderate performance")
    else:
        report.append("✗ Model performance needs improvement")
    
    if metrics['f1_score'] >= 0.8:
        report.append("✓ Good balance between precision and recall")
    elif metrics['f1_score'] >= 0.7:
        report.append("⚠ Moderate balance between precision and recall")
    else:
        report.append("✗ Poor balance between precision and recall")
    
    report_text = "\n".join(report)
    
    if save_path:
        with open(save_path, "w") as f:
            f.write(report_text)
        print(f"Evaluation report saved to {save_path}")
    
    print(report_text)


def main():
    """
    Main evaluation function
    """
    print("Mental Health Prediction System - Evaluation")
    print("=" * 50)
    
    try:
        # Load model and mapping
        model, label_mapping = load_model_and_mapping()
        print(f"Model loaded successfully")
        print(f"Label mapping: {label_mapping}")
        
        # Load test data
        X_test, y_test = load_test_data()
        print(f"Test data shape: {X_test.shape}")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)
        
        # Calculate metrics
        metrics = calculate_comprehensive_metrics(y_test, y_pred, y_prob, label_mapping)
        
        # Generate plots
        plot_confusion_matrix(
            y_test, y_pred, label_mapping,
            save_path="reports/figures/confusion_matrix_eval.png"
        )
        
        plot_roc_curves(
            y_test, y_prob, label_mapping,
            save_path="reports/figures/roc_curves.png"
        )
        
        plot_precision_recall_curves(
            y_test, y_prob, label_mapping,
            save_path="reports/figures/precision_recall_curves.png"
        )
        
        plot_class_distribution(
            y_test, y_pred, label_mapping,
            save_path="reports/figures/class_distribution.png"
        )
        
        # Generate report
        generate_evaluation_report(
            metrics, 
            save_path="reports/evaluation_report.txt"
        )
        
        print("\nEvaluation completed successfully!")
        
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
        raise


if __name__ == "__main__":
    main()
