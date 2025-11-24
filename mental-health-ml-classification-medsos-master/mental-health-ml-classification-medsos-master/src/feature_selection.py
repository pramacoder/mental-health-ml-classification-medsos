"""
Feature Selection Module for Happiness Index Prediction
Implements Pearson Correlation, Spearman Rank Correlation, and ANOVA F-Test
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr, f_oneway
from sklearn.feature_selection import f_regression
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import (
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN,
    FIGURES_DIR
)


def pearson_correlation_selection(X, y, threshold=0.3, p_value_threshold=0.05):
    """
    Select numerical features using Pearson Correlation
    
    Args:
        X: DataFrame with numerical features
        y: Target variable (continuous)
        threshold: Minimum absolute correlation coefficient (default: 0.3)
        p_value_threshold: Maximum p-value for significance (default: 0.05)
        
    Returns:
        dict: Results containing selected features, correlations, and p-values
    """
    print(f"\n{'='*60}")
    print("PEARSON CORRELATION FEATURE SELECTION")
    print(f"{'='*60}")
    
    results = {
        'method': 'Pearson Correlation',
        'selected_features': [],
        'correlations': {},
        'p_values': {},
        'all_features': []
    }
    
    # Calculate correlation for each numerical feature
    for feature in X.columns:
        if X[feature].dtype in [np.int64, np.float64]:
            # Calculate Pearson correlation
            corr, p_value = pearsonr(X[feature], y)
            
            results['all_features'].append(feature)
            results['correlations'][feature] = corr
            results['p_values'][feature] = p_value
            
            # Select if meets criteria
            if abs(corr) > threshold and p_value < p_value_threshold:
                results['selected_features'].append(feature)
                print(f"  ✓ {feature}: r={corr:.4f}, p={p_value:.4f}")
            else:
                reason = []
                if abs(corr) <= threshold:
                    reason.append(f"|r|={abs(corr):.4f} <= {threshold}")
                if p_value >= p_value_threshold:
                    reason.append(f"p={p_value:.4f} >= {p_value_threshold}")
                print(f"  ✗ {feature}: {', '.join(reason)}")
    
    print(f"\n✓ Selected {len(results['selected_features'])} features out of {len(results['all_features'])}")
    
    return results


def spearman_correlation_selection(X, y, threshold=0.3, p_value_threshold=0.05):
    """
    Select numerical features using Spearman Rank Correlation
    
    Args:
        X: DataFrame with numerical features
        y: Target variable (continuous)
        threshold: Minimum absolute correlation coefficient (default: 0.3)
        p_value_threshold: Maximum p-value for significance (default: 0.05)
        
    Returns:
        dict: Results containing selected features, correlations, and p-values
    """
    print(f"\n{'='*60}")
    print("SPEARMAN RANK CORRELATION FEATURE SELECTION")
    print(f"{'='*60}")
    
    results = {
        'method': 'Spearman Rank Correlation',
        'selected_features': [],
        'correlations': {},
        'p_values': {},
        'all_features': []
    }
    
    # Calculate correlation for each numerical feature
    for feature in X.columns:
        if X[feature].dtype in [np.int64, np.float64]:
            # Calculate Spearman correlation
            corr, p_value = spearmanr(X[feature], y)
            
            results['all_features'].append(feature)
            results['correlations'][feature] = corr
            results['p_values'][feature] = p_value
            
            # Select if meets criteria
            if abs(corr) > threshold and p_value < p_value_threshold:
                results['selected_features'].append(feature)
                print(f"  ✓ {feature}: ρ={corr:.4f}, p={p_value:.4f}")
            else:
                reason = []
                if abs(corr) <= threshold:
                    reason.append(f"|ρ|={abs(corr):.4f} <= {threshold}")
                if p_value >= p_value_threshold:
                    reason.append(f"p={p_value:.4f} >= {p_value_threshold}")
                print(f"  ✗ {feature}: {', '.join(reason)}")
    
    print(f"\n✓ Selected {len(results['selected_features'])} features out of {len(results['all_features'])}")
    
    return results


def anova_f_test_selection(X, y, p_value_threshold=0.05):
    """
    Select categorical features using ANOVA F-Test
    
    Args:
        X: DataFrame with categorical features
        y: Target variable (continuous)
        p_value_threshold: Maximum p-value for significance (default: 0.05)
        
    Returns:
        dict: Results containing selected features, F-statistics, and p-values
    """
    print(f"\n{'='*60}")
    print("ANOVA F-TEST FEATURE SELECTION (Categorical)")
    print(f"{'='*60}")
    
    results = {
        'method': 'ANOVA F-Test',
        'selected_features': [],
        'f_statistics': {},
        'p_values': {},
        'all_features': []
    }
    
    # Calculate ANOVA for each categorical feature
    for feature in X.columns:
        if X[feature].dtype == 'object' or X[feature].dtype.name == 'category':
            # Get unique groups
            groups = []
            group_names = []
            
            for group_name in X[feature].unique():
                group_data = y[X[feature] == group_name]
                if len(group_data) > 0:
                    groups.append(group_data.values)
                    group_names.append(group_name)
            
            if len(groups) < 2:
                print(f"  ✗ {feature}: Insufficient groups (< 2)")
                continue
            
            # Perform ANOVA F-test
            f_stat, p_value = f_oneway(*groups)
            
            results['all_features'].append(feature)
            results['f_statistics'][feature] = f_stat
            results['p_values'][feature] = p_value
            
            # Select if significant
            if p_value < p_value_threshold:
                results['selected_features'].append(feature)
                print(f"  ✓ {feature}: F={f_stat:.4f}, p={p_value:.4f} (SIGNIFICANT)")
            else:
                print(f"  ✗ {feature}: F={f_stat:.4f}, p={p_value:.4f} (NOT SIGNIFICANT)")
    
    print(f"\n✓ Selected {len(results['selected_features'])} features out of {len(results['all_features'])}")
    
    return results


def plot_correlation_heatmap(pearson_results, spearman_results, save_path=None):
    """
    Plot correlation heatmaps for Pearson and Spearman results
    
    Args:
        pearson_results: Results from Pearson correlation selection
        spearman_results: Results from Spearman correlation selection
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Pearson heatmap
    if pearson_results['selected_features']:
        pearson_data = {
            'Feature': pearson_results['selected_features'],
            'Correlation': [pearson_results['correlations'][f] for f in pearson_results['selected_features']]
        }
        pearson_df = pd.DataFrame(pearson_data).sort_values('Correlation', key=abs, ascending=False)
        
        sns.barplot(data=pearson_df, x='Correlation', y='Feature', ax=axes[0], palette='coolwarm')
        axes[0].set_title('Pearson Correlation with Happiness Index', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Correlation Coefficient (r)')
        axes[0].axvline(x=0, color='black', linestyle='--', linewidth=0.5)
    
    # Spearman heatmap
    if spearman_results['selected_features']:
        spearman_data = {
            'Feature': spearman_results['selected_features'],
            'Correlation': [spearman_results['correlations'][f] for f in spearman_results['selected_features']]
        }
        spearman_df = pd.DataFrame(spearman_data).sort_values('Correlation', key=abs, ascending=False)
        
        sns.barplot(data=spearman_df, x='Correlation', y='Feature', ax=axes[1], palette='coolwarm')
        axes[1].set_title('Spearman Rank Correlation with Happiness Index', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Correlation Coefficient (ρ)')
        axes[1].axvline(x=0, color='black', linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Correlation heatmap saved to: {save_path}")
    
    plt.show()


def plot_anova_results(anova_results, save_path=None):
    """
    Plot ANOVA F-test results
    
    Args:
        anova_results: Results from ANOVA F-test selection
        save_path: Path to save the plot
    """
    if not anova_results['selected_features']:
        print("No categorical features selected, skipping ANOVA plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    anova_data = {
        'Feature': anova_results['selected_features'],
        'F-Statistic': [anova_results['f_statistics'][f] for f in anova_results['selected_features']],
        'p-value': [anova_results['p_values'][f] for f in anova_results['selected_features']]
    }
    anova_df = pd.DataFrame(anova_data).sort_values('F-Statistic', ascending=False)
    
    bars = ax.barh(anova_df['Feature'], anova_df['F-Statistic'], color='steelblue')
    ax.set_xlabel('F-Statistic', fontsize=12)
    ax.set_ylabel('Categorical Feature', fontsize=12)
    ax.set_title('ANOVA F-Test Results for Categorical Features', fontsize=14, fontweight='bold')
    
    # Add p-value annotations
    for i, (idx, row) in enumerate(anova_df.iterrows()):
        ax.text(row['F-Statistic'] + 0.5, i, f"p={row['p-value']:.4f}", 
                va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ ANOVA results plot saved to: {save_path}")
    
    plt.show()


def combine_feature_selection_results(pearson_results, spearman_results, anova_results):
    """
    Combine results from all three feature selection methods
    
    Args:
        pearson_results: Results from Pearson correlation
        spearman_results: Results from Spearman correlation
        anova_results: Results from ANOVA F-test
        
    Returns:
        dict: Combined results with final selected features
    """
    print(f"\n{'='*60}")
    print("COMBINING FEATURE SELECTION RESULTS")
    print(f"{'='*60}")
    
    # Union of selected features (feature selected by any method)
    all_selected = set()
    
    all_selected.update(pearson_results['selected_features'])
    all_selected.update(spearman_results['selected_features'])
    all_selected.update(anova_results['selected_features'])
    
    # Separate numerical and categorical
    numerical_selected = [f for f in all_selected if f in NUMERICAL_FEATURES]
    categorical_selected = [f for f in all_selected if f in CATEGORICAL_FEATURES]
    
    combined_results = {
        'all_selected': list(all_selected),
        'numerical_selected': numerical_selected,
        'categorical_selected': categorical_selected,
        'pearson_results': pearson_results,
        'spearman_results': spearman_results,
        'anova_results': anova_results,
        'summary': {
            'total_features': len(all_selected),
            'numerical_features': len(numerical_selected),
            'categorical_features': len(categorical_selected),
            'selected_by_pearson': len(pearson_results['selected_features']),
            'selected_by_spearman': len(spearman_results['selected_features']),
            'selected_by_anova': len(anova_results['selected_features'])
        }
    }
    
    print(f"\n📊 Summary:")
    print(f"  Total selected features: {combined_results['summary']['total_features']}")
    print(f"    - Numerical: {combined_results['summary']['numerical_features']}")
    print(f"    - Categorical: {combined_results['summary']['categorical_features']}")
    print(f"\n  Selection breakdown:")
    print(f"    - Selected by Pearson: {combined_results['summary']['selected_by_pearson']}")
    print(f"    - Selected by Spearman: {combined_results['summary']['selected_by_spearman']}")
    print(f"    - Selected by ANOVA: {combined_results['summary']['selected_by_anova']}")
    
    print(f"\n✓ Final selected features:")
    for feature in sorted(combined_results['all_selected']):
        methods = []
        if feature in pearson_results['selected_features']:
            methods.append('Pearson')
        if feature in spearman_results['selected_features']:
            methods.append('Spearman')
        if feature in anova_results['selected_features']:
            methods.append('ANOVA')
        print(f"  - {feature} (selected by: {', '.join(methods)})")
    
    return combined_results


def perform_feature_selection(X, y, 
                              pearson_threshold=0.3, 
                              spearman_threshold=0.3,
                              p_value_threshold=0.05,
                              plot_results=True):
    """
    Perform complete feature selection using all three methods
    
    Args:
        X: DataFrame with all features
        y: Target variable (continuous)
        pearson_threshold: Threshold for Pearson correlation
        spearman_threshold: Threshold for Spearman correlation
        p_value_threshold: P-value threshold for all tests
        plot_results: Whether to generate plots
        
    Returns:
        dict: Combined feature selection results
    """
    print("\n" + "="*60)
    print("FEATURE SELECTION PIPELINE")
    print("="*60)
    
    # Separate numerical and categorical features
    numerical_cols = [col for col in X.columns if X[col].dtype in [np.int64, np.float64]]
    categorical_cols = [col for col in X.columns if X[col].dtype == 'object' or X[col].dtype.name == 'category']
    
    X_numerical = X[numerical_cols]
    X_categorical = X[categorical_cols] if categorical_cols else pd.DataFrame()
    
    print(f"\n📊 Feature breakdown:")
    print(f"  Numerical features: {len(numerical_cols)}")
    print(f"  Categorical features: {len(categorical_cols)}")
    
    # Pearson correlation (numerical)
    pearson_results = pearson_correlation_selection(
        X_numerical, y, 
        threshold=pearson_threshold, 
        p_value_threshold=p_value_threshold
    )
    
    # Spearman correlation (numerical)
    spearman_results = spearman_correlation_selection(
        X_numerical, y,
        threshold=spearman_threshold,
        p_value_threshold=p_value_threshold
    )
    
    # ANOVA F-test (categorical)
    if len(categorical_cols) > 0:
        anova_results = anova_f_test_selection(
            X_categorical, y,
            p_value_threshold=p_value_threshold
        )
    else:
        anova_results = {
            'method': 'ANOVA F-Test',
            'selected_features': [],
            'f_statistics': {},
            'p_values': {},
            'all_features': []
        }
        print("\n⚠ No categorical features found, skipping ANOVA")
    
    # Combine results
    combined_results = combine_feature_selection_results(
        pearson_results, spearman_results, anova_results
    )
    
    # Generate plots
    if plot_results:
        plot_correlation_heatmap(
            pearson_results, spearman_results,
            save_path=FIGURES_DIR / "correlation_heatmap.png"
        )
        
        if anova_results['selected_features']:
            plot_anova_results(
                anova_results,
                save_path=FIGURES_DIR / "anova_results.png"
            )
    
    return combined_results


if __name__ == "__main__":
    # Example usage
    from data_preparation import prepare_data
    
    # Load data
    df = prepare_data(use_kaggle=False, save_processed=False)
    
    # Prepare features and target
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    feature_cols = [col for col in feature_cols if col != TARGET_COLUMN]
    
    X = df[feature_cols]
    y = df[TARGET_COLUMN]
    
    # Perform feature selection
    results = perform_feature_selection(X, y)
    
    print(f"\n✅ Feature selection completed!")

