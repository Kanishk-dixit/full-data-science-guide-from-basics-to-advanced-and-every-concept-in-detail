"""
Model Evaluation - Hyperparameter Tuning
=========================================
Optimize model performance through hyperparameter tuning.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV,
    cross_val_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from scipy.stats import randint, uniform
import time

# ============================================================================
# 1. GRID SEARCH
# ============================================================================

def grid_search_example():
    """Exhaustive search over parameter grid"""
    print("\n1. GRID SEARCH")
    print("-" * 60)
    
    # Generate data
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define parameter grid
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    print(f"Parameter grid size: {np.prod([len(v) for v in param_grid.values()])} combinations")
    
    # Create model
    rf = RandomForestClassifier(random_state=42)
    
    # Grid search
    print("\nRunning Grid Search...")
    start_time = time.time()
    
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    
    # Results
    print(f"\nTime taken: {elapsed_time:.2f} seconds")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    print(f"Test score: {grid_search.score(X_test, y_test):.4f}")
    
    # Show top 5 parameter combinations
    print("\nTop 5 parameter combinations:")
    results = grid_search.cv_results_
    indices = np.argsort(results['mean_test_score'])[::-1][:5]
    
    for i, idx in enumerate(indices, 1):
        print(f"\n{i}. Score: {results['mean_test_score'][idx]:.4f}")
        print(f"   Params: {results['params'][idx]}")


# ============================================================================
# 2. RANDOM SEARCH
# ============================================================================

def random_search_example():
    """Random sampling of parameter space"""
    print("\n2. RANDOM SEARCH")
    print("-" * 60)
    
    # Generate data
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define parameter distributions
    param_distributions = {
        'n_estimators': randint(50, 300),
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': randint(2, 20),
        'min_samples_leaf': randint(1, 10),
        'max_features': ['sqrt', 'log2', None]
    }
    
    # Create model
    rf = RandomForestClassifier(random_state=42)
    
    # Random search
    print("\nRunning Random Search...")
    start_time = time.time()
    
    random_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_distributions,
        n_iter=50,  # Number of random combinations to try
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    random_search.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    
    # Results
    print(f"\nTime taken: {elapsed_time:.2f} seconds")
    print(f"Best parameters: {random_search.best_params_}")
    print(f"Best cross-validation score: {random_search.best_score_:.4f}")
    print(f"Test score: {random_search.score(X_test, y_test):.4f}")
    
    print("\n✅ Random Search advantages:")
    print("  - Faster than Grid Search")
    print("  - Can explore larger parameter space")
    print("  - Often finds good solutions quickly")


# ============================================================================
# 3. HYPERPARAMETER TUNING FOR DIFFERENT MODELS
# ============================================================================

def tune_gradient_boosting():
    """Tune Gradient Boosting parameters"""
    print("\n3. GRADIENT BOOSTING TUNING")
    print("-" * 60)
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.3],
        'max_depth': [3, 5, 7],
        'subsample': [0.8, 1.0]
    }
    
    gb = GradientBoostingClassifier(random_state=42)
    
    grid_search = GridSearchCV(
        gb, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    print(f"Test score: {grid_search.score(X_test, y_test):.4f}")


def tune_svm():
    """Tune SVM parameters"""
    print("\n4. SVM TUNING")
    print("-" * 60)
    
    X, y = make_classification(n_samples=500, n_features=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
        'kernel': ['rbf', 'poly']
    }
    
    svm = SVC(random_state=42)
    
    grid_search = GridSearchCV(
        svm, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    print(f"Test score: {grid_search.score(X_test, y_test):.4f}")


# ============================================================================
# 4. NESTED CROSS-VALIDATION
# ============================================================================

def nested_cross_validation():
    """Proper evaluation with nested CV"""
    print("\n5. NESTED CROSS-VALIDATION")
    print("-" * 60)
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10, None]
    }
    
    rf = RandomForestClassifier(random_state=42)
    
    # Inner CV for hyperparameter tuning
    inner_cv = GridSearchCV(rf, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
    
    # Outer CV for model evaluation
    outer_scores = cross_val_score(inner_cv, X, y, cv=5, scoring='accuracy', n_jobs=-1)
    
    print(f"Nested CV scores: {outer_scores}")
    print(f"Mean score: {outer_scores.mean():.4f} (+/- {outer_scores.std() * 2:.4f})")
    
    print("\n✅ Why Nested CV?")
    print("  - Avoids optimistic bias from tuning on test set")
    print("  - Provides unbiased estimate of model performance")
    print("  - Inner loop: hyperparameter tuning")
    print("  - Outer loop: model evaluation")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("HYPERPARAMETER TUNING")
    print("=" * 80)
    
    grid_search_example()
    random_search_example()
    tune_gradient_boosting()
    tune_svm()
    nested_cross_validation()
    
    print("\n" + "=" * 80)
    print("TUNING STRATEGIES:")
    print("=" * 80)
    print("""
    GRID SEARCH:
    ✅ Exhaustive search
    ✅ Guaranteed to find best combination in grid
    ❌ Slow for large parameter spaces
    ❌ Exponential growth with parameters
    
    RANDOM SEARCH:
    ✅ Faster than grid search
    ✅ Can explore larger spaces
    ✅ Often finds good solutions quickly
    ❌ May miss optimal combination
    
    BAYESIAN OPTIMIZATION:
    ✅ Most efficient
    ✅ Uses past results to guide search
    ✅ Good for expensive models
    ❌ More complex to implement
    
    BEST PRACTICES:
    1. Start with Random Search for exploration
    2. Use Grid Search for fine-tuning
    3. Always use cross-validation
    4. Consider nested CV for unbiased estimates
    5. Monitor for overfitting
    6. Set reasonable parameter ranges
    7. Use n_jobs=-1 for parallel processing
    
    COMMON PARAMETERS TO TUNE:
    
    Random Forest:
    - n_estimators: [100, 200, 500]
    - max_depth: [10, 20, None]
    - min_samples_split: [2, 5, 10]
    - min_samples_leaf: [1, 2, 4]
    
    Gradient Boosting:
    - n_estimators: [100, 200, 500]
    - learning_rate: [0.01, 0.1, 0.3]
    - max_depth: [3, 5, 7]
    - subsample: [0.8, 1.0]
    
    SVM:
    - C: [0.1, 1, 10, 100]
    - gamma: ['scale', 0.001, 0.01, 0.1]
    - kernel: ['rbf', 'poly', 'sigmoid']
    """)
