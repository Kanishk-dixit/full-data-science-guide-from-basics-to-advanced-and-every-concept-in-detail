"""
MACHINE LEARNING - TRAIN TEST SPLIT
====================================

THE MOST IMPORTANT CONCEPT IN MACHINE LEARNING!

WHAT IS TRAIN-TEST SPLIT?
--------------------------
Dividing your dataset into two parts:
1. TRAINING SET: Used to train the model (teach it patterns)
2. TEST SET: Used to evaluate the model (see if it learned well)

WHY IS THIS CRITICAL?
---------------------
Imagine studying for an exam:
- Training set = Practice problems you study from
- Test set = Actual exam questions (you haven't seen before)

If you memorize practice problems, you might fail the real exam!
Similarly, models can "memorize" training data but fail on new data.

THIS IS CALLED OVERFITTING - the biggest problem in ML!
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================================
# CONCEPT 1: Basic Train-Test Split
# ============================================================================

def basic_train_test_split(X, y, test_size=0.2, random_state=42):
    """
    Splits data into training and testing sets.
    
    PARAMETERS:
    -----------
    X: Features (input variables)
       - Example: age, income, education
    
    y: Target (what we want to predict)
       - Example: will customer buy? (yes/no)
    
    test_size: Proportion for testing
       - 0.2 = 20% for testing, 80% for training
       - Common values: 0.2, 0.25, 0.3
    
    random_state: Seed for reproducibility
       - Same seed = same split every time
       - Important for comparing models fairly
    
    WHY 80-20 SPLIT?
    ----------------
    - 80% training: Enough data to learn patterns
    - 20% testing: Enough data to evaluate reliably
    
    Other common splits:
    - 70-30: When you have less data
    - 90-10: When you have lots of data
    - 60-20-20: Train-Validation-Test (for hyperparameter tuning)
    
    RETURNS:
    --------
    X_train: Training features
    X_test: Testing features
    y_train: Training target
    y_test: Testing target
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
    )
    
    print(f"Total samples: {len(X)}")
    print(f"Training samples: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"Testing samples: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    
    return X_train, X_test, y_train, y_test


# ============================================================================
# CONCEPT 2: Why Train-Test Split Matters
# ============================================================================

def demonstrate_overfitting():
    """
    Shows what happens WITHOUT proper train-test split.
    
    THE PROBLEM:
    ------------
    If you train and test on the same data, you get falsely high accuracy!
    The model just memorized the data instead of learning patterns.
    
    ANALOGY:
    --------
    Teacher gives students practice problems.
    Exam has THE SAME problems.
    Students score 100% but learned nothing!
    """
    # Create sample data
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10
    y = 2 * X + 1 + np.random.randn(100, 1) * 2  # y = 2x + 1 + noise
    
    # BAD PRACTICE: Train and test on same data
    model_bad = LinearRegression()
    model_bad.fit(X, y)
    predictions_bad = model_bad.predict(X)
    score_bad = r2_score(y, predictions_bad)
    
    # GOOD PRACTICE: Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model_good = LinearRegression()
    model_good.fit(X_train, y_train)
    predictions_good = model_good.predict(X_test)
    score_good = r2_score(y_test, predictions_good)
    
    print("=" * 70)
    print("OVERFITTING DEMONSTRATION")
    print("=" * 70)
    print(f"\nBAD: Training and testing on same data")
    print(f"R² Score: {score_bad:.4f} (Looks perfect but meaningless!)")
    
    print(f"\nGOOD: Proper train-test split")
    print(f"R² Score: {score_good:.4f} (Realistic performance)")
    
    print("\nKEY INSIGHT:")
    print("The 'bad' score is artificially high because the model")
    print("is tested on data it has already seen during training!")


# ============================================================================
# CONCEPT 3: Stratified Split for Classification
# ============================================================================

def stratified_split(X, y):
    """
    Maintains class distribution in train and test sets.
    
    WHY STRATIFY?
    -------------
    Imagine dataset with 90% class A, 10% class B.
    Random split might give:
    - Train: 95% A, 5% B
    - Test: 80% A, 20% B
    
    Now train and test have different distributions!
    Model trained on 95% A will be tested on 80% A.
    
    STRATIFICATION ensures both sets have 90% A, 10% B.
    
    WHEN TO USE:
    ------------
    - Classification problems (not regression)
    - Imbalanced datasets
    - Small datasets
    - When class distribution matters
    
    EXAMPLE:
    --------
    Medical diagnosis: 95% healthy, 5% sick
    Without stratification, test set might have 0% sick patients!
    """
    # Count class distribution
    unique, counts = np.unique(y, return_counts=True)
    print("Original class distribution:")
    for cls, count in zip(unique, counts):
        print(f"  Class {cls}: {count} ({count/len(y)*100:.1f}%)")
    
    # Regular split (might not preserve distribution)
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Stratified split (preserves distribution)
    X_train_strat, X_test_strat, y_train_strat, y_test_strat = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("\nRegular split - Test set distribution:")
    unique, counts = np.unique(y_test_reg, return_counts=True)
    for cls, count in zip(unique, counts):
        print(f"  Class {cls}: {count} ({count/len(y_test_reg)*100:.1f}%)")
    
    print("\nStratified split - Test set distribution:")
    unique, counts = np.unique(y_test_strat, return_counts=True)
    for cls, count in zip(unique, counts):
        print(f"  Class {cls}: {count} ({count/len(y_test_strat)*100:.1f}%)")
    
    return X_train_strat, X_test_strat, y_train_strat, y_test_strat


# ============================================================================
# CONCEPT 4: Cross-Validation
# ============================================================================

def cross_validation_demo(X, y, n_folds=5):
    """
    Uses multiple train-test splits for more reliable evaluation.
    
    THE PROBLEM WITH SINGLE SPLIT:
    -------------------------------
    One split might be lucky or unlucky!
    - Lucky: Test set has easy examples → High score
    - Unlucky: Test set has hard examples → Low score
    
    SOLUTION: K-Fold Cross-Validation
    ----------------------------------
    1. Split data into K parts (folds)
    2. Train K times, each time using different fold as test set
    3. Average the K scores
    
    EXAMPLE (5-Fold):
    -----------------
    Fold 1: Train on [2,3,4,5], Test on [1]
    Fold 2: Train on [1,3,4,5], Test on [2]
    Fold 3: Train on [1,2,4,5], Test on [3]
    Fold 4: Train on [1,2,3,5], Test on [4]
    Fold 5: Train on [1,2,3,4], Test on [5]
    
    Final score = Average of 5 test scores
    
    ADVANTAGES:
    -----------
    - More reliable estimate
    - Uses all data for both training and testing
    - Reduces variance in evaluation
    
    DISADVANTAGES:
    --------------
    - Takes K times longer (trains K models)
    - Not suitable for time series (breaks temporal order)
    
    WHEN TO USE:
    ------------
    - Small datasets (maximize data usage)
    - Model comparison (more reliable)
    - Hyperparameter tuning
    - When you need confidence in results
    """
    model = LogisticRegression(max_iter=1000)
    
    # Single train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    single_score = model.score(X_test, y_test)
    
    # K-Fold Cross-Validation
    cv_scores = cross_val_score(model, X, y, cv=n_folds)
    
    print("=" * 70)
    print("CROSS-VALIDATION DEMONSTRATION")
    print("=" * 70)
    print(f"\nSingle train-test split:")
    print(f"  Accuracy: {single_score:.4f}")
    
    print(f"\n{n_folds}-Fold Cross-Validation:")
    print(f"  Fold scores: {cv_scores}")
    print(f"  Mean accuracy: {cv_scores.mean():.4f}")
    print(f"  Std deviation: {cv_scores.std():.4f}")
    
    print(f"\nINTERPRETATION:")
    print(f"  The model achieves {cv_scores.mean():.1%} accuracy on average")
    print(f"  with ±{cv_scores.std():.1%} variation across folds")
    
    return cv_scores


# ============================================================================
# CONCEPT 5: Time Series Split
# ============================================================================

def time_series_split_demo():
    """
    Special splitting for time series data.
    
    WHY DIFFERENT FOR TIME SERIES?
    -------------------------------
    Regular random split breaks temporal order!
    
    WRONG: Train on [Jan, Mar, May], Test on [Feb, Apr, Jun]
    - You're using future data to predict the past!
    - This is called "data leakage"
    - Results will be unrealistically good
    
    RIGHT: Train on [Jan, Feb, Mar], Test on [Apr, May, Jun]
    - Train on past, test on future
    - Mimics real-world scenario
    
    TIME SERIES CROSS-VALIDATION:
    ------------------------------
    Fold 1: Train [1,2,3], Test [4]
    Fold 2: Train [1,2,3,4], Test [5]
    Fold 3: Train [1,2,3,4,5], Test [6]
    
    Training set grows, always predicting future!
    
    EXAMPLE USE CASES:
    ------------------
    - Stock price prediction
    - Sales forecasting
    - Weather prediction
    - Any data with temporal dependency
    """
    # Create time series data
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    values = np.cumsum(np.random.randn(100)) + 100  # Random walk
    
    df = pd.DataFrame({'date': dates, 'value': values})
    
    print("=" * 70)
    print("TIME SERIES SPLIT DEMONSTRATION")
    print("=" * 70)
    
    # WRONG: Random split
    train_wrong, test_wrong = train_test_split(df, test_size=0.2, random_state=42)
    print("\nWRONG - Random split:")
    print(f"  Train dates: {train_wrong['date'].min()} to {train_wrong['date'].max()}")
    print(f"  Test dates: {test_wrong['date'].min()} to {test_wrong['date'].max()}")
    print("  ⚠️ Test dates are mixed with training dates!")
    
    # RIGHT: Temporal split
    split_point = int(len(df) * 0.8)
    train_right = df[:split_point]
    test_right = df[split_point:]
    print("\nRIGHT - Temporal split:")
    print(f"  Train dates: {train_right['date'].min()} to {train_right['date'].max()}")
    print(f"  Test dates: {test_right['date'].min()} to {test_right['date'].max()}")
    print("  ✓ Test dates are all after training dates!")


# ============================================================================
# CONCEPT 6: Data Leakage
# ============================================================================

def demonstrate_data_leakage():
    """
    Shows the danger of data leakage.
    
    WHAT IS DATA LEAKAGE?
    ---------------------
    When information from test set "leaks" into training process.
    Results in unrealistically good performance that won't work in production.
    
    COMMON CAUSES:
    --------------
    1. Scaling before split
    2. Feature selection before split
    3. Using future information
    4. Duplicates across train/test
    5. Target leakage (feature contains target info)
    
    EXAMPLE OF LEAKAGE:
    -------------------
    WRONG:
    1. Scale entire dataset (test data influences scaling!)
    2. Split into train/test
    3. Train model
    
    RIGHT:
    1. Split into train/test
    2. Scale training data
    3. Apply same scaling to test data
    4. Train model
    """
    # Create sample data
    np.random.seed(42)
    X = np.random.randn(1000, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    print("=" * 70)
    print("DATA LEAKAGE DEMONSTRATION")
    print("=" * 70)
    
    # WRONG: Scale before split (LEAKAGE!)
    scaler_wrong = StandardScaler()
    X_scaled_wrong = scaler_wrong.fit_transform(X)  # Uses ALL data!
    X_train_wrong, X_test_wrong, y_train_wrong, y_test_wrong = train_test_split(
        X_scaled_wrong, y, test_size=0.2, random_state=42
    )
    
    model_wrong = LogisticRegression()
    model_wrong.fit(X_train_wrong, y_train_wrong)
    score_wrong = model_wrong.score(X_test_wrong, y_test_wrong)
    
    # RIGHT: Scale after split (NO LEAKAGE)
    X_train_right, X_test_right, y_train_right, y_test_right = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    scaler_right = StandardScaler()
    X_train_scaled = scaler_right.fit_transform(X_train_right)  # Only training data!
    X_test_scaled = scaler_right.transform(X_test_right)  # Apply to test
    
    model_right = LogisticRegression()
    model_right.fit(X_train_scaled, y_train_right)
    score_right = model_right.score(X_test_scaled, y_test_right)
    
    print("\nWRONG (with leakage):")
    print(f"  Accuracy: {score_wrong:.4f}")
    print("  ⚠️ Test data influenced the scaling!")
    
    print("\nRIGHT (no leakage):")
    print(f"  Accuracy: {score_right:.4f}")
    print("  ✓ Test data never seen during preprocessing!")
    
    print("\nKEY RULE:")
    print("  ALWAYS split first, then preprocess!")
    print("  Test set should be completely unseen until final evaluation!")


# ============================================================================
# CONCEPT 7: Validation Set (Train-Val-Test Split)
# ============================================================================

def train_val_test_split(X, y):
    """
    Creates three sets: training, validation, and test.
    
    WHY THREE SETS?
    ---------------
    - TRAINING: Learn model parameters
    - VALIDATION: Tune hyperparameters (model settings)
    - TEST: Final evaluation (never touched until the end!)
    
    ANALOGY:
    --------
    - Training: Practice problems
    - Validation: Practice exams (to adjust study strategy)
    - Test: Final exam (the real deal)
    
    TYPICAL SPLIT:
    --------------
    60% Train, 20% Validation, 20% Test
    or
    70% Train, 15% Validation, 15% Test
    
    WORKFLOW:
    ---------
    1. Train model on training set
    2. Evaluate on validation set
    3. Adjust hyperparameters based on validation performance
    4. Repeat steps 1-3 until satisfied
    5. Final evaluation on test set (only once!)
    
    HYPERPARAMETERS EXAMPLES:
    -------------------------
    - Learning rate
    - Number of trees in random forest
    - Depth of decision tree
    - Regularization strength
    """
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Second split: separate train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42  # 0.25 of 0.8 = 0.2 of total
    )
    
    print("=" * 70)
    print("TRAIN-VALIDATION-TEST SPLIT")
    print("=" * 70)
    print(f"\nTotal samples: {len(X)}")
    print(f"Training: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"Validation: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
    print(f"Test: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    
    # Demonstrate usage
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    train_score = model.score(X_train, y_train)
    val_score = model.score(X_val, y_val)
    test_score = model.score(X_test, y_test)
    
    print(f"\nModel Performance:")
    print(f"  Training accuracy: {train_score:.4f}")
    print(f"  Validation accuracy: {val_score:.4f}")
    print(f"  Test accuracy: {test_score:.4f}")
    
    if train_score > val_score + 0.1:
        print("\n⚠️ OVERFITTING DETECTED!")
        print("  Training score much higher than validation")
        print("  Model memorized training data")
        print("  Solutions: Regularization, more data, simpler model")
    
    if val_score > test_score + 0.05:
        print("\n⚠️ VALIDATION OVERFITTING!")
        print("  Hyperparameters tuned too much on validation set")
        print("  Solution: Use cross-validation instead")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("TRAIN-TEST SPLIT COMPREHENSIVE GUIDE")
    print("=" * 70)
    
    # Create sample dataset
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_classes=2,
        weights=[0.7, 0.3],  # Imbalanced
        random_state=42
    )
    
    # 1. Basic split
    print("\n1. BASIC TRAIN-TEST SPLIT")
    print("=" * 70)
    X_train, X_test, y_train, y_test = basic_train_test_split(X, y)
    
    # 2. Overfitting demonstration
    print("\n2. WHY TRAIN-TEST SPLIT MATTERS")
    demonstrate_overfitting()
    
    # 3. Stratified split
    print("\n3. STRATIFIED SPLIT")
    print("=" * 70)
    X_train_s, X_test_s, y_train_s, y_test_s = stratified_split(X, y)
    
    # 4. Cross-validation
    print("\n4. CROSS-VALIDATION")
    cv_scores = cross_validation_demo(X, y, n_folds=5)
    
    # 5. Time series split
    print("\n5. TIME SERIES SPLIT")
    time_series_split_demo()
    
    # 6. Data leakage
    print("\n6. DATA LEAKAGE")
    demonstrate_data_leakage()
    
    # 7. Train-val-test split
    print("\n7. TRAIN-VALIDATION-TEST SPLIT")
    splits = train_val_test_split(X, y)


"""
COMPLETE SUMMARY: TRAIN-TEST SPLIT
===================================

WHY IT EXISTS:
--------------
To evaluate if your model learned patterns (good) or memorized data (bad).

GOLDEN RULES:
-------------
1. ALWAYS split before any preprocessing
2. NEVER touch test set until final evaluation
3. Use stratification for imbalanced classification
4. Use temporal split for time series
5. Use cross-validation for small datasets
6. Keep test set completely separate

COMMON MISTAKES:
----------------
1. ❌ Scaling before splitting (data leakage!)
2. ❌ Feature selection before splitting (data leakage!)
3. ❌ Random split for time series (breaks temporal order!)
4. ❌ Testing multiple times and picking best (overfitting to test set!)
5. ❌ Not stratifying imbalanced data
6. ❌ Too small test set (unreliable evaluation)
7. ❌ Too small train set (model can't learn)

DECISION GUIDE:
---------------

Dataset Size:
- Small (<1000): Use cross-validation
- Medium (1000-100k): 80-20 split
- Large (>100k): 90-10 split

Problem Type:
- Classification (imbalanced): Stratified split
- Classification (balanced): Regular split
- Regression: Regular split
- Time series: Temporal split

Need Hyperparameter Tuning:
- Yes: Use train-val-test (60-20-20)
- No: Use train-test (80-20)

REAL-WORLD WORKFLOW:
--------------------
1. Load data
2. Initial exploration (on full data - OK)
3. SPLIT into train/test
4. All preprocessing on train only
5. Apply same preprocessing to test
6. Train model on train set
7. Evaluate on test set
8. If tuning needed, use validation set or cross-validation
9. Final model evaluation on test set (once!)

NEXT CONCEPTS TO LEARN:
-----------------------
- Cross-validation strategies
- Hyperparameter tuning
- Model evaluation metrics
- Ensemble methods
- Feature engineering
- Model deployment

REMEMBER:
---------
"Train on the past, test on the future"
"If it seems too good to be true, check for data leakage"
"Test set is sacred - touch it only once!"
"""
