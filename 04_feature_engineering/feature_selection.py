"""
Feature Engineering - Feature Selection
========================================
Selecting the most important features to improve model performance and reduce complexity.

WHY Feature Selection?
- Reduces overfitting by removing irrelevant features
- Improves model performance and training speed
- Reduces computational cost
- Makes models more interpretable
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    SelectKBest, f_classif, f_regression, chi2, mutual_info_classif,
    RFE, SelectFromModel, VarianceThreshold
)
from sklearn.linear_model import Lasso, LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# 1. FILTER METHODS - Statistical Tests
# ============================================================================

def filter_methods_example():
    """Filter methods: Select features based on statistical tests"""
    
    print("\n" + "="*80)
    print("1. FILTER METHODS")
    print("="*80)
    
    # Create sample classification data
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=10,
                               n_redundant=5, n_repeated=0, random_state=42)
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=feature_names)
    
    # Method 1: Variance Threshold
    print("\n1.1 Variance Threshold (Remove low-variance features)")
    print("-" * 60)
    selector = VarianceThreshold(threshold=0.1)
    X_high_var = selector.fit_transform(X_df)
    selected_features = X_df.columns[selector.get_support()].tolist()
    print(f"Original features: {X_df.shape[1]}")
    print(f"After variance threshold: {X_high_var.shape[1]}")
    print(f"Removed {X_df.shape[1] - X_high_var.shape[1]} low-variance features")
    
    # Method 2: Univariate Statistical Tests (ANOVA F-test)
    print("\n1.2 ANOVA F-test (Univariate feature selection)")
    print("-" * 60)
    selector = SelectKBest(score_func=f_classif, k=10)
    X_selected = selector.fit_transform(X, y)
    
    # Get scores and p-values
    scores = pd.DataFrame({
        'feature': feature_names,
        'score': selector.scores_,
        'p_value': selector.pvalues_
    }).sort_values('score', ascending=False)
    
    print("\nTop 10 features by F-score:")
    print(scores.head(10))
    
    # Method 3: Chi-Square Test (for non-negative features)
    print("\n1.3 Chi-Square Test")
    print("-" * 60)
    # Make features non-negative for chi2
    X_positive = X - X.min() + 1
    selector = SelectKBest(score_func=chi2, k=10)
    selector.fit(X_positive, y)
    
    chi2_scores = pd.DataFrame({
        'feature': feature_names,
        'chi2_score': selector.scores_
    }).sort_values('chi2_score', ascending=False)
    
    print("\nTop 10 features by Chi-Square score:")
    print(chi2_scores.head(10))
    
    # Method 4: Mutual Information
    print("\n1.4 Mutual Information")
    print("-" * 60)
    selector = SelectKBest(score_func=mutual_info_classif, k=10)
    selector.fit(X, y)
    
    mi_scores = pd.DataFrame({
        'feature': feature_names,
        'mi_score': selector.scores_
    }).sort_values('mi_score', ascending=False)
    
    print("\nTop 10 features by Mutual Information:")
    print(mi_scores.head(10))


# ============================================================================
# 2. WRAPPER METHODS - Recursive Feature Elimination
# ============================================================================

def wrapper_methods_example():
    """Wrapper methods: Use model performance to select features"""
    
    print("\n" + "="*80)
    print("2. WRAPPER METHODS - Recursive Feature Elimination (RFE)")
    print("="*80)
    
    # Create sample data
    X, y = make_classification(n_samples=500, n_features=15, n_informative=8,
                               n_redundant=3, random_state=42)
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    
    # RFE with Random Forest
    print("\n2.1 RFE with Random Forest")
    print("-" * 60)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    rfe = RFE(estimator=model, n_features_to_select=8, step=1)
    rfe.fit(X, y)
    
    rfe_results = pd.DataFrame({
        'feature': feature_names,
        'selected': rfe.support_,
        'ranking': rfe.ranking_
    }).sort_values('ranking')
    
    print("\nRFE Results:")
    print(rfe_results)
    print(f"\nSelected features: {rfe_results[rfe_results['selected']]['feature'].tolist()}")
    
    # RFE with Logistic Regression
    print("\n2.2 RFE with Logistic Regression")
    print("-" * 60)
    model = LogisticRegression(max_iter=1000, random_state=42)
    rfe = RFE(estimator=model, n_features_to_select=8)
    rfe.fit(X, y)
    
    print(f"Selected features: {[feature_names[i] for i, selected in enumerate(rfe.support_) if selected]}")


# ============================================================================
# 3. EMBEDDED METHODS - Feature Importance
# ============================================================================

def embedded_methods_example():
    """Embedded methods: Feature selection during model training"""
    
    print("\n" + "="*80)
    print("3. EMBEDDED METHODS")
    print("="*80)
    
    # Create sample data
    X, y = make_classification(n_samples=500, n_features=20, n_informative=10,
                               n_redundant=5, random_state=42)
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=feature_names)
    
    # Method 1: L1 Regularization (Lasso)
    print("\n3.1 L1 Regularization (Lasso)")
    print("-" * 60)
    lasso = LogisticRegression(penalty='l1', C=0.1, solver='liblinear', random_state=42)
    lasso.fit(X, y)
    
    lasso_coef = pd.DataFrame({
        'feature': feature_names,
        'coefficient': np.abs(lasso.coef_[0])
    }).sort_values('coefficient', ascending=False)
    
    print("\nFeature coefficients (absolute values):")
    print(lasso_coef)
    
    # Select features with non-zero coefficients
    selected_features = lasso_coef[lasso_coef['coefficient'] > 0]['feature'].tolist()
    print(f"\nFeatures with non-zero coefficients: {len(selected_features)}")
    
    # Method 2: Tree-based Feature Importance
    print("\n3.2 Random Forest Feature Importance")
    print("-" * 60)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nFeature Importances:")
    print(importance_df)
    
    # Method 3: SelectFromModel
    print("\n3.3 SelectFromModel (Automatic threshold)")
    print("-" * 60)
    selector = SelectFromModel(rf, threshold='median', prefit=True)
    X_selected = selector.transform(X)
    
    selected_features = [feature_names[i] for i, selected in enumerate(selector.get_support()) if selected]
    print(f"Selected {len(selected_features)} features above median importance:")
    print(selected_features)


# ============================================================================
# 4. CORRELATION-BASED SELECTION
# ============================================================================

def correlation_based_selection():
    """Remove highly correlated features"""
    
    print("\n" + "="*80)
    print("4. CORRELATION-BASED FEATURE SELECTION")
    print("="*80)
    
    # Create sample data with correlations
    np.random.seed(42)
    n_samples = 500
    
    # Create correlated features
    feature1 = np.random.randn(n_samples)
    feature2 = feature1 + np.random.randn(n_samples) * 0.1  # Highly correlated
    feature3 = np.random.randn(n_samples)
    feature4 = feature3 + np.random.randn(n_samples) * 0.1  # Highly correlated
    feature5 = np.random.randn(n_samples)  # Independent
    
    df = pd.DataFrame({
        'feature1': feature1,
        'feature2': feature2,
        'feature3': feature3,
        'feature4': feature4,
        'feature5': feature5
    })
    
    # Calculate correlation matrix
    corr_matrix = df.corr().abs()
    print("\nCorrelation Matrix:")
    print(corr_matrix)
    
    # Find highly correlated pairs
    threshold = 0.8
    high_corr_pairs = []
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if corr_matrix.iloc[i, j] > threshold:
                high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))
    
    print(f"\nHighly correlated pairs (threshold > {threshold}):")
    for feat1, feat2, corr in high_corr_pairs:
        print(f"  {feat1} <-> {feat2}: {corr:.3f}")
    
    # Remove one feature from each correlated pair
    features_to_remove = set()
    for feat1, feat2, _ in high_corr_pairs:
        features_to_remove.add(feat2)  # Remove the second feature
    
    print(f"\nFeatures to remove: {features_to_remove}")
    df_reduced = df.drop(columns=list(features_to_remove))
    print(f"Reduced from {df.shape[1]} to {df_reduced.shape[1]} features")


# ============================================================================
# 5. COMPREHENSIVE FEATURE SELECTION PIPELINE
# ============================================================================

def comprehensive_feature_selection():
    """Complete feature selection pipeline"""
    
    print("\n" + "="*80)
    print("5. COMPREHENSIVE FEATURE SELECTION PIPELINE")
    print("="*80)
    
    # Load real dataset
    diabetes = load_diabetes()
    X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
    y = diabetes.target
    
    print(f"\nOriginal dataset: {X.shape[1]} features")
    print(f"Features: {list(X.columns)}")
    
    # Step 1: Remove low variance features
    print("\nStep 1: Remove low variance features")
    selector = VarianceThreshold(threshold=0.01)
    X_step1 = selector.fit_transform(X)
    features_step1 = X.columns[selector.get_support()].tolist()
    print(f"  Remaining features: {len(features_step1)}")
    
    # Step 2: Remove highly correlated features
    print("\nStep 2: Remove highly correlated features")
    X_step1_df = pd.DataFrame(X_step1, columns=features_step1)
    corr_matrix = X_step1_df.corr().abs()
    
    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper_triangle.columns if any(upper_triangle[column] > 0.8)]
    
    X_step2_df = X_step1_df.drop(columns=to_drop)
    print(f"  Removed {len(to_drop)} correlated features")
    print(f"  Remaining features: {X_step2_df.shape[1]}")
    
    # Step 3: Select top features using Random Forest
    print("\nStep 3: Select top features using Random Forest importance")
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_step2_df, y)
    
    importance_df = pd.DataFrame({
        'feature': X_step2_df.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Select top 5 features
    top_features = importance_df.head(5)['feature'].tolist()
    print(f"  Top 5 features: {top_features}")
    
    print("\nFinal feature importances:")
    print(importance_df.head(5))
    
    return top_features


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("FEATURE SELECTION METHODS")
    print("=" * 80)
    
    # Run all examples
    filter_methods_example()
    wrapper_methods_example()
    embedded_methods_example()
    correlation_based_selection()
    comprehensive_feature_selection()
    
    print("\n" + "=" * 80)
    print("KEY TAKEAWAYS:")
    print("=" * 80)
    print("""
    FILTER METHODS (Fast, model-agnostic):
    - Variance Threshold: Remove constant/low-variance features
    - Statistical Tests: ANOVA, Chi-Square, Mutual Information
    - Pros: Fast, works with any model
    - Cons: Ignores feature interactions
    
    WRAPPER METHODS (Accurate, computationally expensive):
    - RFE: Recursively removes least important features
    - Forward/Backward Selection
    - Pros: Considers feature interactions
    - Cons: Slow, risk of overfitting
    
    EMBEDDED METHODS (Balance of speed and accuracy):
    - L1 Regularization (Lasso): Shrinks coefficients to zero
    - Tree-based importance: Random Forest, XGBoost
    - Pros: Fast, considers feature interactions
    - Cons: Model-specific
    
    BEST PRACTICES:
    1. Start with filter methods to remove obvious bad features
    2. Remove highly correlated features
    3. Use embedded methods for final selection
    4. Always validate on holdout set
    5. Consider domain knowledge
    """)
