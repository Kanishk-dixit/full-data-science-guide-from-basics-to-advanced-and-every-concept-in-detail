"""
Utility Helper Functions
=========================
Common helper functions for data science tasks.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def quick_eda(df):
    """Quick exploratory data analysis"""
    print("="*80)
    print("QUICK EDA SUMMARY")
    print("="*80)
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    
    print("\n" + "-"*80)
    print("Column Info:")
    print("-"*80)
    print(df.info())
    
    print("\n" + "-"*80)
    print("Missing Values:")
    print("-"*80)
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing': missing,
        'Percentage': missing_pct
    })
    print(missing_df[missing_df['Missing'] > 0])
    
    print("\n" + "-"*80)
    print("Numerical Summary:")
    print("-"*80)
    print(df.describe())
    
    print("\n" + "-"*80)
    print("Categorical Columns:")
    print("-"*80)
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        print(f"\n{col}: {df[col].nunique()} unique values")
        print(df[col].value_counts().head())


def plot_confusion_matrix(y_true, y_pred, labels=None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model, feature_names, top_n=10):
    """Plot feature importance"""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 6))
    plt.title(f'Top {top_n} Feature Importances')
    plt.bar(range(top_n), importances[indices])
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def detect_outliers_iqr(df, column):
    """Detect outliers using IQR method"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    
    print(f"Column: {column}")
    print(f"Lower bound: {lower_bound:.2f}")
    print(f"Upper bound: {upper_bound:.2f}")
    print(f"Number of outliers: {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")
    
    return outliers


def memory_usage_summary(df):
    """Show memory usage of dataframe"""
    memory = df.memory_usage(deep=True)
    total_mb = memory.sum() / 1024**2
    
    print("Memory Usage by Column:")
    print("-"*40)
    for col, mem in memory.items():
        print(f"{col}: {mem / 1024**2:.2f} MB")
    print("-"*40)
    print(f"Total: {total_mb:.2f} MB")


if __name__ == "__main__":
    print("Helper functions loaded successfully!")
    print("\nAvailable functions:")
    print("- quick_eda(df)")
    print("- plot_confusion_matrix(y_true, y_pred, labels)")
    print("- plot_feature_importance(model, feature_names, top_n)")
    print("- detect_outliers_iqr(df, column)")
    print("- memory_usage_summary(df)")
