"""
Model Evaluation - Metrics & Validation
========================================
Understanding evaluation metrics and validation strategies.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    mean_squared_error, mean_absolute_error, r2_score
)
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# 1. CLASSIFICATION METRICS
# ============================================================================

def classification_metrics_example():
    """Demonstrate classification evaluation metrics"""
    print("\n1. CLASSIFICATION METRICS")
    print("-" * 60)
    
    # Generate imbalanced data
    X, y = make_classification(n_samples=1000, n_classes=2, weights=[0.9, 0.1],
                               n_features=20, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    print("\nBasic Metrics:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
    
    # Confusion Matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print("\n[[TN  FP]")
    print(" [FN  TP]]")
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Explain metrics
    print("\n" + "="*60)
    print("METRIC EXPLANATIONS:")
    print("="*60)
    print("""
    Accuracy = (TP + TN) / Total
    - Overall correctness
    - ⚠️ Misleading for imbalanced data
    
    Precision = TP / (TP + FP)
    - Of predicted positives, how many are correct?
    - Use when False Positives are costly
    - Example: Spam detection (don't want to mark real emails as spam)
    
    Recall = TP / (TP + FN)
    - Of actual positives, how many did we catch?
    - Use when False Negatives are costly
    - Example: Disease detection (don't want to miss sick patients)
    
    F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
    - Harmonic mean of precision and recall
    - Use when you need balance between precision and recall
    
    ROC-AUC = Area Under ROC Curve
    - Measures model's ability to distinguish classes
    - 0.5 = random, 1.0 = perfect
    """)


# ============================================================================
# 2. REGRESSION METRICS
# ============================================================================

def regression_metrics_example():
    """Demonstrate regression evaluation metrics"""
    print("\n2. REGRESSION METRICS")
    print("-" * 60)
    
    # Generate data
    X, y = make_regression(n_samples=1000, n_features=10, noise=10, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\nRegression Metrics:")
    print(f"MSE (Mean Squared Error): {mse:.4f}")
    print(f"RMSE (Root Mean Squared Error): {rmse:.4f}")
    print(f"MAE (Mean Absolute Error): {mae:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate MAPE
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    print(f"MAPE (Mean Absolute Percentage Error): {mape:.2f}%")
    
    print("\n" + "="*60)
    print("METRIC EXPLANATIONS:")
    print("="*60)
    print("""
    MSE = Average of (actual - predicted)²
    - Penalizes large errors heavily
    - Not in original units
    
    RMSE = √MSE
    - In same units as target variable
    - More interpretable than MSE
    
    MAE = Average of |actual - predicted|
    - In same units as target
    - Less sensitive to outliers than RMSE
    
    R² Score = 1 - (SS_res / SS_tot)
    - Proportion of variance explained
    - Range: -∞ to 1 (1 = perfect)
    - 0 = model is as good as predicting mean
    
    MAPE = Average of |(actual - predicted) / actual| * 100
    - Percentage error
    - Easy to interpret
    - ⚠️ Undefined when actual = 0
    """)


# ============================================================================
# 3. CROSS-VALIDATION
# ============================================================================

def cross_validation_example():
    """Demonstrate cross-validation techniques"""
    print("\n3. CROSS-VALIDATION")
    print("-" * 60)
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # K-Fold Cross-Validation
    print("\n3.1 K-Fold Cross-Validation (k=5)")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=kfold, scoring='accuracy')
    
    print(f"Fold scores: {scores}")
    print(f"Mean accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    # Stratified K-Fold (maintains class distribution)
    print("\n3.2 Stratified K-Fold Cross-Validation")
    skfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skfold, scoring='accuracy')
    
    print(f"Fold scores: {scores}")
    print(f"Mean accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    print("\n" + "="*60)
    print("CROSS-VALIDATION STRATEGIES:")
    print("="*60)
    print("""
    K-Fold:
    - Split data into k equal parts
    - Train on k-1, test on 1
    - Repeat k times
    - Use: General purpose
    
    Stratified K-Fold:
    - Maintains class distribution in each fold
    - Use: Imbalanced classification
    
    Leave-One-Out (LOO):
    - k = n (number of samples)
    - Use: Small datasets
    - ⚠️ Computationally expensive
    
    Time Series Split:
    - Respects temporal order
    - Use: Time series data
    - Never shuffle!
    
    BEST PRACTICES:
    - Use 5 or 10 folds typically
    - Stratified for classification
    - Always shuffle (except time series)
    - Report mean ± std
    """)


# ============================================================================
# 4. TRAIN-TEST-VALIDATION SPLIT
# ============================================================================

def train_test_val_split_example():
    """Demonstrate proper data splitting"""
    print("\n4. TRAIN-TEST-VALIDATION SPLIT")
    print("-" * 60)
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    
    # First split: separate test set (20%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Second split: separate validation set (20% of remaining = 16% of total)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
    )
    
    print(f"Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
    print(f"Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
    
    print("\n" + "="*60)
    print("DATA SPLIT PURPOSE:")
    print("="*60)
    print("""
    Training Set (60-80%):
    - Used to train the model
    - Model learns patterns from this data
    
    Validation Set (10-20%):
    - Used during training for hyperparameter tuning
    - Helps prevent overfitting
    - Used to select best model
    
    Test Set (10-20%):
    - NEVER used during training
    - Final evaluation of model performance
    - Simulates real-world performance
    
    IMPORTANT:
    - Test set should be touched ONLY ONCE at the end
    - Use stratify=y for classification
    - Set random_state for reproducibility
    """)


# ============================================================================
# 5. LEARNING CURVES
# ============================================================================

def learning_curves_example():
    """Demonstrate learning curves for diagnosing model performance"""
    print("\n5. LEARNING CURVES")
    print("-" * 60)
    
    from sklearn.model_selection import learning_curve
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='accuracy'
    )
    
    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)
    
    print("\nLearning Curve Results:")
    print(f"Final training score: {train_mean[-1]:.4f}")
    print(f"Final validation score: {val_mean[-1]:.4f}")
    print(f"Gap: {train_mean[-1] - val_mean[-1]:.4f}")
    
    print("\n" + "="*60)
    print("INTERPRETING LEARNING CURVES:")
    print("="*60)
    print("""
    High Training Score + Low Validation Score:
    → OVERFITTING
    → Solutions: More data, regularization, simpler model
    
    Low Training Score + Low Validation Score:
    → UNDERFITTING
    → Solutions: More features, complex model, less regularization
    
    Both Scores High and Close:
    → GOOD FIT
    → Model is generalizing well
    
    Both Scores Low but Close:
    → HIGH BIAS
    → Need better features or more complex model
    """)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("MODEL EVALUATION - METRICS & VALIDATION")
    print("=" * 80)
    
    classification_metrics_example()
    regression_metrics_example()
    cross_validation_example()
    train_test_val_split_example()
    learning_curves_example()
    
    print("\n" + "=" * 80)
    print("EVALUATION CHECKLIST:")
    print("=" * 80)
    print("""
    ✅ Choose appropriate metrics for your problem
    ✅ Use cross-validation for robust estimates
    ✅ Keep test set separate until final evaluation
    ✅ Check for overfitting/underfitting
    ✅ Consider class imbalance
    ✅ Report confidence intervals (mean ± std)
    ✅ Use stratification for classification
    ✅ Never tune on test set!
    """)
