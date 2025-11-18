"""
SUPERVISED LEARNING - COMPLETE GUIDE
=====================================

WHAT IS SUPERVISED LEARNING?
-----------------------------
Learning from labeled data (data with answers).
Like a teacher (supervisor) showing examples with correct answers.

TYPES:
------
1. CLASSIFICATION: Predict categories (spam/not spam, cat/dog)
2. REGRESSION: Predict numbers (price, temperature, age)

KEY DIFFERENCE:
---------------
Classification: "Is this email spam?" → YES or NO
Regression: "What will the house price be?" → $350,000
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, classification_report,
                            mean_squared_error, r2_score, mean_absolute_error)

# Classification algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Regression algorithms
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================================
# CLASSIFICATION ALGORITHMS
# ============================================================================

class ClassificationGuide:
    """
    Complete guide to classification algorithms.
    
    WHEN TO USE CLASSIFICATION:
    ---------------------------
    - Email: spam or not spam
    - Medical: disease or healthy
    - Finance: fraud or legitimate
    - Image: cat, dog, or bird
    - Customer: will buy or won't buy
    """
    
    @staticmethod
    def logistic_regression_explained(X_train, X_test, y_train, y_test):
        """
        LOGISTIC REGRESSION
        ===================
        
        WHAT IT DOES:
        -------------
        Predicts probability of belonging to a class.
        Despite the name, it's for CLASSIFICATION, not regression!
        
        HOW IT WORKS:
        -------------
        1. Calculates weighted sum of features
        2. Applies sigmoid function to get probability (0 to 1)
        3. If probability > 0.5 → Class 1, else → Class 0
        
        FORMULA:
        --------
        P(y=1) = 1 / (1 + e^-(w₁x₁ + w₂x₂ + ... + b))
        
        EXAMPLE:
        --------
        Predicting if customer will buy:
        - Features: age, income, time_on_site
        - Weights: 0.1, 0.3, 0.5
        - Calculation: 0.1*age + 0.3*income + 0.5*time_on_site
        - Sigmoid converts to probability
        
        ADVANTAGES:
        -----------
        ✓ Fast to train
        ✓ Works well for linearly separable data
        ✓ Provides probability estimates
        ✓ Easy to interpret (feature weights)
        ✓ No hyperparameters to tune
        
        DISADVANTAGES:
        --------------
        ✗ Assumes linear relationship
        ✗ Doesn't work well with complex patterns
        ✗ Sensitive to outliers
        
        WHEN TO USE:
        ------------
        - First model to try (baseline)
        - Need probability estimates
        - Need interpretable model
        - Linear relationships in data
        - Fast predictions needed
        """
        print("=" * 70)
        print("LOGISTIC REGRESSION")
        print("=" * 70)
        
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probability of class 1
        
        # Evaluation
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"\nExample predictions:")
        print(f"  Actual: {y_test[:5]}")
        print(f"  Predicted: {y_pred[:5]}")
        print(f"  Probabilities: {y_pred_proba[:5]}")
        
        # Feature importance (weights)
        if X_train.shape[1] <= 10:
            print(f"\nFeature weights:")
            for i, weight in enumerate(model.coef_[0]):
                print(f"  Feature {i}: {weight:.4f}")
        
        return model
    
    @staticmethod
    def decision_tree_explained(X_train, X_test, y_train, y_test):
        """
        DECISION TREE
        =============
        
        WHAT IT DOES:
        -------------
        Makes decisions by asking yes/no questions about features.
        Like a flowchart or game of "20 questions".
        
        HOW IT WORKS:
        -------------
        1. Find best feature to split data
        2. Split data based on that feature
        3. Repeat for each subset
        4. Stop when pure (all same class) or max depth reached
        
        EXAMPLE:
        --------
        Predicting if someone will buy:
        
        Is income > $50k?
        ├─ YES: Is age > 30?
        │  ├─ YES: BUY (90% confidence)
        │  └─ NO: DON'T BUY (70% confidence)
        └─ NO: DON'T BUY (95% confidence)
        
        ADVANTAGES:
        -----------
        ✓ Easy to understand and visualize
        ✓ No need for feature scaling
        ✓ Handles non-linear relationships
        ✓ Works with mixed data types
        ✓ Captures feature interactions
        
        DISADVANTAGES:
        --------------
        ✗ Overfits easily (memorizes training data)
        ✗ Unstable (small data change = different tree)
        ✗ Biased toward features with many values
        
        HYPERPARAMETERS:
        ----------------
        - max_depth: Maximum tree depth (prevent overfitting)
        - min_samples_split: Minimum samples to split a node
        - min_samples_leaf: Minimum samples in leaf node
        
        WHEN TO USE:
        ------------
        - Need interpretable model
        - Have categorical features
        - Non-linear relationships
        - Don't want to scale features
        - Quick baseline model
        """
        print("=" * 70)
        print("DECISION TREE")
        print("=" * 70)
        
        model = DecisionTreeClassifier(
            max_depth=5,  # Limit depth to prevent overfitting
            min_samples_split=20,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"Tree depth: {model.get_depth()}")
        print(f"Number of leaves: {model.get_n_leaves()}")
        
        # Feature importance
        if X_train.shape[1] <= 10:
            print(f"\nFeature importance:")
            for i, importance in enumerate(model.feature_importances_):
                print(f"  Feature {i}: {importance:.4f}")
        
        return model
    
    @staticmethod
    def random_forest_explained(X_train, X_test, y_train, y_test):
        """
        RANDOM FOREST
        =============
        
        WHAT IT DOES:
        -------------
        Combines many decision trees to make better predictions.
        "Wisdom of the crowd" - many weak learners make a strong learner.
        
        HOW IT WORKS:
        -------------
        1. Create many decision trees (e.g., 100 trees)
        2. Each tree trained on random subset of data
        3. Each tree uses random subset of features
        4. Final prediction = majority vote of all trees
        
        EXAMPLE:
        --------
        100 trees vote:
        - 70 trees say "BUY"
        - 30 trees say "DON'T BUY"
        → Final prediction: "BUY" (70% confidence)
        
        WHY RANDOM?
        -----------
        - Random data samples: Each tree sees different data
        - Random features: Each tree considers different features
        - This diversity prevents overfitting!
        
        ADVANTAGES:
        -----------
        ✓ Very accurate (often best out-of-box)
        ✓ Reduces overfitting (compared to single tree)
        ✓ Handles large datasets well
        ✓ Provides feature importance
        ✓ Works with missing values
        ✓ No need for feature scaling
        
        DISADVANTAGES:
        --------------
        ✗ Slower to train (many trees)
        ✗ Slower to predict
        ✗ Less interpretable (black box)
        ✗ Large model size
        
        HYPERPARAMETERS:
        ----------------
        - n_estimators: Number of trees (more = better, but slower)
        - max_depth: Depth of each tree
        - min_samples_split: Minimum samples to split
        - max_features: Features to consider for each split
        
        WHEN TO USE:
        ------------
        - Want high accuracy
        - Have enough computational resources
        - Don't need interpretability
        - Have complex non-linear data
        - Default choice for many problems
        """
        print("=" * 70)
        print("RANDOM FOREST")
        print("=" * 70)
        
        model = RandomForestClassifier(
            n_estimators=100,  # Number of trees
            max_depth=10,
            min_samples_split=20,
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        )
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"Number of trees: {model.n_estimators}")
        
        # Feature importance
        if X_train.shape[1] <= 10:
            print(f"\nFeature importance (averaged across all trees):")
            for i, importance in enumerate(model.feature_importances_):
                print(f"  Feature {i}: {importance:.4f}")
        
        return model
    
    @staticmethod
    def knn_explained(X_train, X_test, y_train, y_test):
        """
        K-NEAREST NEIGHBORS (KNN)
        =========================
        
        WHAT IT DOES:
        -------------
        "You are the average of your 5 closest friends"
        Classifies based on nearest neighbors in feature space.
        
        HOW IT WORKS:
        -------------
        1. Calculate distance to all training points
        2. Find K nearest neighbors
        3. Take majority vote of their classes
        
        EXAMPLE (K=5):
        --------------
        New point to classify:
        - Find 5 nearest neighbors
        - 3 are "spam", 2 are "not spam"
        → Classify as "spam"
        
        DISTANCE METRICS:
        -----------------
        - Euclidean: Straight-line distance (most common)
        - Manhattan: Sum of absolute differences
        - Cosine: Angle between vectors
        
        ADVANTAGES:
        -----------
        ✓ Simple to understand
        ✓ No training phase (lazy learning)
        ✓ Works well with small datasets
        ✓ Naturally handles multi-class
        
        DISADVANTAGES:
        --------------
        ✗ Slow prediction (must check all points)
        ✗ Sensitive to feature scaling (MUST scale!)
        ✗ Curse of dimensionality (bad with many features)
        ✗ Sensitive to irrelevant features
        ✗ Needs lots of memory
        
        HYPERPARAMETERS:
        ----------------
        - n_neighbors (K): Number of neighbors to consider
          - Small K: More sensitive to noise
          - Large K: Smoother decision boundary
          - Typical: 3, 5, 7 (odd numbers for binary classification)
        
        WHEN TO USE:
        ------------
        - Small to medium datasets
        - Need simple baseline
        - Data has clear clusters
        - Low-dimensional data
        """
        print("=" * 70)
        print("K-NEAREST NEIGHBORS")
        print("=" * 70)
        
        # KNN requires feature scaling!
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"Number of neighbors (K): {model.n_neighbors}")
        print("\n⚠️ Note: KNN requires feature scaling!")
        
        return model


# ============================================================================
# REGRESSION ALGORITHMS
# ============================================================================

class RegressionGuide:
    """
    Complete guide to regression algorithms.
    
    WHEN TO USE REGRESSION:
    -----------------------
    - Predict house prices
    - Forecast sales
    - Estimate temperature
    - Predict stock prices
    - Calculate insurance premiums
    """
    
    @staticmethod
    def linear_regression_explained(X_train, X_test, y_train, y_test):
        """
        LINEAR REGRESSION
        =================
        
        WHAT IT DOES:
        -------------
        Finds the best straight line through data points.
        Predicts continuous values based on linear relationships.
        
        FORMULA:
        --------
        y = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
        
        Where:
        - y: prediction
        - x: features
        - w: weights (learned)
        - b: bias/intercept (learned)
        
        EXAMPLE:
        --------
        House price = 100 * sqft + 50 * bedrooms + 10000
        
        If house has 1000 sqft and 3 bedrooms:
        Price = 100*1000 + 50*3 + 10000 = $110,150
        
        HOW IT LEARNS:
        --------------
        Minimizes "error" between predictions and actual values.
        Error = Sum of (predicted - actual)²
        This is called "Least Squares" method.
        
        ADVANTAGES:
        -----------
        ✓ Fast to train
        ✓ Easy to interpret
        ✓ Works well for linear relationships
        ✓ No hyperparameters
        ✓ Provides feature importance (weights)
        
        DISADVANTAGES:
        --------------
        ✗ Assumes linear relationship
        ✗ Sensitive to outliers
        ✗ Can't capture complex patterns
        ✗ Assumes features are independent
        
        ASSUMPTIONS:
        ------------
        1. Linear relationship between X and y
        2. No multicollinearity (features not highly correlated)
        3. Homoscedasticity (constant variance)
        4. Normal distribution of errors
        
        WHEN TO USE:
        ------------
        - First model to try (baseline)
        - Need interpretable model
        - Linear relationships in data
        - Fast predictions needed
        """
        print("=" * 70)
        print("LINEAR REGRESSION")
        print("=" * 70)
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        # Evaluation metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nPerformance Metrics:")
        print(f"  R² Score: {r2:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        
        print(f"\nInterpretation:")
        print(f"  R² = {r2:.2%} of variance explained by model")
        
        # Feature weights
        if X_train.shape[1] <= 10:
            print(f"\nFeature coefficients:")
            for i, coef in enumerate(model.coef_):
                print(f"  Feature {i}: {coef:.4f}")
            print(f"  Intercept: {model.intercept_:.4f}")
        
        return model
    
    @staticmethod
    def ridge_lasso_explained(X_train, X_test, y_train, y_test):
        """
        RIDGE & LASSO REGRESSION
        ========================
        
        WHAT THEY DO:
        -------------
        Linear regression with regularization (penalty for large weights).
        Prevents overfitting by keeping weights small.
        
        RIDGE (L2 Regularization):
        ---------------------------
        Penalty = α * (w₁² + w₂² + ... + wₙ²)
        - Shrinks all weights toward zero
        - Keeps all features
        - Good when all features are relevant
        
        LASSO (L1 Regularization):
        ---------------------------
        Penalty = α * (|w₁| + |w₂| + ... + |wₙ|)
        - Can set some weights to exactly zero
        - Performs feature selection
        - Good when many features are irrelevant
        
        HYPERPARAMETER α (alpha):
        -------------------------
        - α = 0: Regular linear regression
        - Small α: Little regularization
        - Large α: Strong regularization (weights → 0)
        
        EXAMPLE:
        --------
        100 features, only 10 are useful:
        - Linear Regression: Uses all 100 (overfits)
        - Ridge: Shrinks all weights (reduces overfitting)
        - Lasso: Sets 90 weights to zero (feature selection!)
        
        WHEN TO USE:
        ------------
        Ridge:
        - Many correlated features
        - All features somewhat relevant
        - Prevent overfitting
        
        Lasso:
        - Many irrelevant features
        - Want automatic feature selection
        - Need sparse model
        """
        print("=" * 70)
        print("RIDGE & LASSO REGRESSION")
        print("=" * 70)
        
        # Ridge
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train, y_train)
        y_pred_ridge = ridge.predict(X_test)
        r2_ridge = r2_score(y_test, y_pred_ridge)
        
        # Lasso
        lasso = Lasso(alpha=1.0)
        lasso.fit(X_train, y_train)
        y_pred_lasso = lasso.predict(X_test)
        r2_lasso = r2_score(y_test, y_pred_lasso)
        
        print(f"\nRidge Regression:")
        print(f"  R² Score: {r2_ridge:.4f}")
        print(f"  Non-zero coefficients: {np.sum(ridge.coef_ != 0)}")
        
        print(f"\nLasso Regression:")
        print(f"  R² Score: {r2_lasso:.4f}")
        print(f"  Non-zero coefficients: {np.sum(lasso.coef_ != 0)}")
        print(f"  Features eliminated: {np.sum(lasso.coef_ == 0)}")
        
        return ridge, lasso
    
    @staticmethod
    def random_forest_regressor_explained(X_train, X_test, y_train, y_test):
        """
        RANDOM FOREST REGRESSOR
        =======================
        
        Same concept as Random Forest Classifier, but for regression.
        
        HOW IT WORKS:
        -------------
        1. Build many decision trees
        2. Each tree predicts a number
        3. Final prediction = average of all trees
        
        EXAMPLE:
        --------
        Predicting house price:
        - Tree 1: $300,000
        - Tree 2: $320,000
        - Tree 3: $310,000
        → Average: $310,000
        
        ADVANTAGES:
        -----------
        ✓ Handles non-linear relationships
        ✓ Robust to outliers
        ✓ No feature scaling needed
        ✓ Provides feature importance
        ✓ Often very accurate
        
        WHEN TO USE:
        ------------
        - Complex non-linear relationships
        - Want high accuracy
        - Have enough data
        - Don't need interpretability
        """
        print("=" * 70)
        print("RANDOM FOREST REGRESSOR")
        print("=" * 70)
        
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        print(f"\nR² Score: {r2:.4f}")
        print(f"RMSE: {rmse:.4f}")
        
        return model


# ============================================================================
# MODEL COMPARISON
# ============================================================================

def compare_classification_models(X, y):
    """
    Compares all classification algorithms.
    
    HELPS YOU CHOOSE:
    -----------------
    Which algorithm works best for your data?
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features for algorithms that need it
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(max_depth=5),
        'Random Forest': RandomForestClassifier(n_estimators=100),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB(),
        'SVM': SVC(kernel='rbf')
    }
    
    results = []
    
    print("=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    for name, model in models.items():
        # Use scaled data for KNN and SVM
        if name in ['KNN', 'SVM']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        results.append({'Model': name, 'Accuracy': accuracy})
        
        print(f"\n{name}:")
        print(f"  Accuracy: {accuracy:.4f}")
    
    # Create comparison DataFrame
    results_df = pd.DataFrame(results).sort_values('Accuracy', ascending=False)
    
    print("\n" + "=" * 70)
    print("RANKING:")
    print("=" * 70)
    print(results_df.to_string(index=False))
    
    return results_df


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    from sklearn.datasets import make_classification, make_regression
    
    print("=" * 70)
    print("SUPERVISED LEARNING COMPLETE GUIDE")
    print("=" * 70)
    
    # ========================================================================
    # CLASSIFICATION EXAMPLES
    # ========================================================================
    print("\n\n" + "=" * 70)
    print("PART 1: CLASSIFICATION ALGORITHMS")
    print("=" * 70)
    
    # Create classification dataset
    X_class, y_class = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_class, y_class, test_size=0.2, random_state=42
    )
    
    guide = ClassificationGuide()
    
    # 1. Logistic Regression
    guide.logistic_regression_explained(X_train, X_test, y_train, y_test)
    
    # 2. Decision Tree
    guide.decision_tree_explained(X_train, X_test, y_train, y_test)
    
    # 3. Random Forest
    guide.random_forest_explained(X_train, X_test, y_train, y_test)
    
    # 4. KNN
    guide.knn_explained(X_train, X_test, y_train, y_test)
    
    # 5. Compare all models
    print("\n\n")
    compare_classification_models(X_class, y_class)
    
    # ========================================================================
    # REGRESSION EXAMPLES
    # ========================================================================
    print("\n\n" + "=" * 70)
    print("PART 2: REGRESSION ALGORITHMS")
    print("=" * 70)
    
    # Create regression dataset
    X_reg, y_reg = make_regression(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        noise=10,
        random_state=42
    )
    
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    
    reg_guide = RegressionGuide()
    
    # 1. Linear Regression
    reg_guide.linear_regression_explained(X_train_r, X_test_r, y_train_r, y_test_r)
    
    # 2. Ridge & Lasso
    reg_guide.ridge_lasso_explained(X_train_r, X_test_r, y_train_r, y_test_r)
    
    # 3. Random Forest Regressor
    reg_guide.random_forest_regressor_explained(X_train_r, X_test_r, y_train_r, y_test_r)


"""
ALGORITHM SELECTION GUIDE
==========================

CLASSIFICATION:
---------------

Start with: Logistic Regression (fast baseline)
↓
Not accurate enough?
↓
Try: Random Forest (usually best)
↓
Still not good?
↓
Try: Gradient Boosting (XGBoost, LightGBM)
↓
Need interpretability?
↓
Use: Decision Tree or Logistic Regression

REGRESSION:
-----------

Start with: Linear Regression (fast baseline)
↓
Not accurate enough?
↓
Try: Random Forest Regressor
↓
Still not good?
↓
Try: Gradient Boosting Regressor
↓
Many irrelevant features?
↓
Use: Lasso Regression

QUICK REFERENCE:
================

NEED SPEED? → Logistic/Linear Regression
NEED ACCURACY? → Random Forest, Gradient Boosting
NEED INTERPRETABILITY? → Decision Tree, Linear/Logistic Regression
HAVE MANY FEATURES? → Lasso, Random Forest
HAVE SMALL DATA? → KNN, Naive Bayes
HAVE LARGE DATA? → Random Forest, Gradient Boosting

NEXT TOPICS:
============
- Ensemble methods (XGBoost, LightGBM, CatBoost)
- Model evaluation metrics
- Hyperparameter tuning
- Feature engineering
- Handling imbalanced data
- Model interpretation (SHAP, LIME)
"""
