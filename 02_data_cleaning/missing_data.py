"""
DATA CLEANING - HANDLING MISSING DATA
======================================

WHY IS MISSING DATA A PROBLEM?
-------------------------------
Most machine learning algorithms cannot handle missing values (NaN, None, null).
Missing data can occur due to:
- Data entry errors
- Sensor failures
- Survey non-responses
- Data corruption
- Merging datasets

IMPACT OF MISSING DATA:
-----------------------
- Reduces sample size
- Introduces bias
- Reduces statistical power
- Can lead to wrong conclusions
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================================
# CONCEPT 1: Detecting Missing Data
# ============================================================================

def analyze_missing_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyzes missing data patterns in a DataFrame.
    
    WHY ANALYZE FIRST?
    ------------------
    Understanding missing data patterns helps choose the right strategy:
    - Random missing: Safe to impute
    - Systematic missing: May indicate underlying issue
    - Too much missing: Consider dropping the column
    
    RETURNS:
    --------
    DataFrame with missing data statistics for each column
    """
    missing_stats = pd.DataFrame({
        'column': df.columns,
        'missing_count': df.isnull().sum().values,
        'missing_percentage': (df.isnull().sum() / len(df) * 100).values,
        'dtype': df.dtypes.values
    })
    
    # Sort by missing percentage
    missing_stats = missing_stats.sort_values('missing_percentage', ascending=False)
    
    # Add recommendation
    def get_recommendation(pct):
        if pct == 0:
            return "No action needed"
        elif pct < 5:
            return "Safe to impute or drop rows"
        elif pct < 30:
            return "Consider imputation"
        else:
            return "Consider dropping column"
    
    missing_stats['recommendation'] = missing_stats['missing_percentage'].apply(get_recommendation)
    
    return missing_stats


def visualize_missing_data(df: pd.DataFrame):
    """
    Creates visualizations for missing data patterns.
    
    WHY VISUALIZE?
    --------------
    Visual patterns reveal:
    - Which columns have most missing data
    - Correlations between missing values
    - Whether missing data is random or systematic
    """
    # Missing data heatmap
    plt.figure(figsize=(12, 6))
    sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')
    plt.title('Missing Data Pattern (Yellow = Missing)')
    plt.tight_layout()
    plt.savefig('../data/missing_data_heatmap.png')
    plt.close()
    
    # Missing data bar chart
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]
    
    if len(missing_pct) > 0:
        plt.figure(figsize=(10, 6))
        missing_pct.plot(kind='bar')
        plt.title('Percentage of Missing Data by Column')
        plt.ylabel('Missing %')
        plt.xlabel('Column')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('../data/missing_data_bars.png')
        plt.close()


# ============================================================================
# CONCEPT 2: Dropping Missing Data
# ============================================================================

def drop_missing_data(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """
    Drops rows or columns with too much missing data.
    
    WHEN TO DROP:
    -------------
    - Column has >50% missing data (usually not recoverable)
    - Row has missing values in critical columns
    - Dataset is large enough to afford losing data
    
    WHEN NOT TO DROP:
    -----------------
    - Small dataset (every row matters)
    - Missing data is informative (e.g., "income not reported" might indicate high income)
    - Can impute accurately
    
    PARAMETERS:
    -----------
    threshold: Drop columns with missing % above this (0.5 = 50%)
    """
    print(f"Original shape: {df.shape}")
    
    # Drop columns with too much missing data
    missing_pct = df.isnull().sum() / len(df)
    cols_to_drop = missing_pct[missing_pct > threshold].index
    
    if len(cols_to_drop) > 0:
        print(f"Dropping columns: {list(cols_to_drop)}")
        df = df.drop(columns=cols_to_drop)
    
    # Drop rows with any missing data
    df_clean = df.dropna()
    
    print(f"After dropping: {df_clean.shape}")
    print(f"Rows removed: {len(df) - len(df_clean)} ({(len(df) - len(df_clean))/len(df)*100:.1f}%)")
    
    return df_clean


# ============================================================================
# CONCEPT 3: Simple Imputation
# ============================================================================

def simple_imputation(df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
    """
    Fills missing values with simple statistics.
    
    STRATEGIES:
    -----------
    1. MEAN: Average of non-missing values
       - Use for: Normally distributed numerical data
       - Pros: Simple, fast
       - Cons: Reduces variance, affected by outliers
    
    2. MEDIAN: Middle value
       - Use for: Skewed numerical data, data with outliers
       - Pros: Robust to outliers
       - Cons: Still reduces variance
    
    3. MODE: Most frequent value
       - Use for: Categorical data
       - Pros: Preserves most common category
       - Cons: Ignores distribution
    
    4. CONSTANT: Fixed value (e.g., 0, -1, "Unknown")
       - Use for: When missing has meaning
       - Pros: Explicit handling
       - Cons: Can introduce bias
    
    EXAMPLE:
    --------
    Original: [1, 2, NaN, 4, 5]
    Mean: [1, 2, 3, 4, 5]  (3 is the mean)
    Median: [1, 2, 3, 4, 5]  (3 is the median)
    """
    df_imputed = df.copy()
    
    # Separate numerical and categorical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    
    # Impute numerical columns
    if len(numerical_cols) > 0:
        imputer = SimpleImputer(strategy=strategy)
        df_imputed[numerical_cols] = imputer.fit_transform(df[numerical_cols])
        print(f"Imputed {len(numerical_cols)} numerical columns with {strategy}")
    
    # Impute categorical columns with mode
    if len(categorical_cols) > 0:
        imputer = SimpleImputer(strategy='most_frequent')
        df_imputed[categorical_cols] = imputer.fit_transform(df[categorical_cols])
        print(f"Imputed {len(categorical_cols)} categorical columns with mode")
    
    return df_imputed


# ============================================================================
# CONCEPT 4: Forward Fill and Backward Fill
# ============================================================================

def fill_time_series(df: pd.DataFrame, method: str = 'ffill') -> pd.DataFrame:
    """
    Fills missing values using adjacent values (for time series).
    
    METHODS:
    --------
    1. FORWARD FILL (ffill): Use previous value
       - Logic: "Value probably stayed the same"
       - Example: [1, 2, NaN, NaN, 5] → [1, 2, 2, 2, 5]
       - Use for: Slowly changing values (temperature, stock prices)
    
    2. BACKWARD FILL (bfill): Use next value
       - Logic: "Use future known value"
       - Example: [1, 2, NaN, NaN, 5] → [1, 2, 5, 5, 5]
       - Use for: Less common, when future value is more relevant
    
    3. INTERPOLATION: Linear interpolation between values
       - Logic: "Value changed gradually"
       - Example: [1, 2, NaN, NaN, 5] → [1, 2, 3, 4, 5]
       - Use for: Smooth trends
    
    WHY FOR TIME SERIES?
    --------------------
    Time series data has temporal dependency - values close in time
    are usually similar. Using adjacent values makes sense.
    """
    df_filled = df.copy()
    
    if method == 'ffill':
        df_filled = df_filled.fillna(method='ffill')
        print("Applied forward fill")
    elif method == 'bfill':
        df_filled = df_filled.fillna(method='bfill')
        print("Applied backward fill")
    elif method == 'interpolate':
        # Only interpolate numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        df_filled[numerical_cols] = df_filled[numerical_cols].interpolate(method='linear')
        print("Applied linear interpolation")
    
    return df_filled


# ============================================================================
# CONCEPT 5: KNN Imputation
# ============================================================================

def knn_imputation(df: pd.DataFrame, n_neighbors: int = 5) -> pd.DataFrame:
    """
    Fills missing values using K-Nearest Neighbors.
    
    HOW IT WORKS:
    -------------
    1. Find K most similar rows (based on other features)
    2. Take average of their values
    3. Use that average to fill missing value
    
    EXAMPLE:
    --------
    Row with missing age:
    - Find 5 most similar people (same gender, income, education)
    - Their ages: [25, 27, 26, 28, 24]
    - Fill with average: 26
    
    ADVANTAGES:
    -----------
    - Considers relationships between features
    - More accurate than simple mean/median
    - Preserves data distribution better
    
    DISADVANTAGES:
    --------------
    - Slower (needs to calculate distances)
    - Requires scaling features first
    - Doesn't work well with categorical data
    
    PARAMETERS:
    -----------
    n_neighbors: How many similar rows to consider (typically 3-10)
    """
    # Only use numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    df_numerical = df[numerical_cols].copy()
    
    # Apply KNN imputation
    imputer = KNNImputer(n_neighbors=n_neighbors)
    df_imputed = pd.DataFrame(
        imputer.fit_transform(df_numerical),
        columns=numerical_cols,
        index=df.index
    )
    
    # Combine with non-numerical columns
    df_result = df.copy()
    df_result[numerical_cols] = df_imputed
    
    print(f"Applied KNN imputation with {n_neighbors} neighbors")
    return df_result


# ============================================================================
# CONCEPT 6: Iterative Imputation (MICE)
# ============================================================================

def iterative_imputation(df: pd.DataFrame, max_iter: int = 10) -> pd.DataFrame:
    """
    Fills missing values using Multiple Imputation by Chained Equations (MICE).
    
    HOW IT WORKS:
    -------------
    1. Start with simple imputation (e.g., mean)
    2. For each column with missing values:
       a. Use other columns to predict missing values
       b. Update the column with predictions
    3. Repeat until convergence or max iterations
    
    EXAMPLE:
    --------
    Dataset: Age, Income, Education (all have missing values)
    
    Iteration 1:
    - Fill all with mean
    - Predict Age using Income and Education
    - Predict Income using Age and Education
    - Predict Education using Age and Income
    
    Iteration 2:
    - Repeat with updated values
    - Continue until values stabilize
    
    ADVANTAGES:
    -----------
    - Most sophisticated method
    - Captures complex relationships
    - Often most accurate
    
    DISADVANTAGES:
    --------------
    - Slowest method
    - Can overfit on small datasets
    - Requires careful validation
    
    WHEN TO USE:
    ------------
    - Multiple columns have missing data
    - Features are correlated
    - Accuracy is critical
    - Have enough data
    """
    # Only use numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    df_numerical = df[numerical_cols].copy()
    
    # Apply iterative imputation
    imputer = IterativeImputer(max_iter=max_iter, random_state=42)
    df_imputed = pd.DataFrame(
        imputer.fit_transform(df_numerical),
        columns=numerical_cols,
        index=df.index
    )
    
    # Combine with non-numerical columns
    df_result = df.copy()
    df_result[numerical_cols] = df_imputed
    
    print(f"Applied iterative imputation with {max_iter} iterations")
    return df_result


# ============================================================================
# CONCEPT 7: Creating Missing Indicator
# ============================================================================

def add_missing_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates binary columns indicating where data was missing.
    
    WHY CREATE INDICATORS?
    ----------------------
    Sometimes the FACT that data is missing is informative:
    - "Income not reported" might indicate high income
    - "Test not taken" might indicate poor performance
    - Missing medical data might indicate healthy patients
    
    This preserves that information even after imputation.
    
    EXAMPLE:
    --------
    Original:
    Age: [25, NaN, 30, NaN]
    
    After adding indicator:
    Age: [25, 27, 30, 28]  (imputed)
    Age_missing: [0, 1, 0, 1]  (indicator)
    
    Now the model knows which values were originally missing!
    """
    df_result = df.copy()
    
    # Find columns with missing data
    cols_with_missing = df.columns[df.isnull().any()].tolist()
    
    # Create indicator columns
    for col in cols_with_missing:
        indicator_col = f"{col}_was_missing"
        df_result[indicator_col] = df[col].isnull().astype(int)
        print(f"Created indicator: {indicator_col}")
    
    return df_result


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MISSING DATA HANDLING DEMONSTRATION")
    print("=" * 70)
    
    # Create sample dataset with missing values
    np.random.seed(42)
    n_samples = 1000
    
    df = pd.DataFrame({
        'age': np.random.normal(35, 10, n_samples),
        'income': np.random.normal(50000, 15000, n_samples),
        'education_years': np.random.normal(14, 3, n_samples),
        'credit_score': np.random.normal(700, 50, n_samples),
        'category': np.random.choice(['A', 'B', 'C'], n_samples)
    })
    
    # Introduce missing values (MCAR - Missing Completely At Random)
    missing_mask = np.random.random(df.shape) < 0.1  # 10% missing
    df = df.mask(missing_mask)
    
    print(f"\nCreated dataset with shape: {df.shape}")
    print(f"Total missing values: {df.isnull().sum().sum()}")
    
    # 1. Analyze missing data
    print("\n" + "=" * 70)
    print("1. ANALYZING MISSING DATA")
    print("=" * 70)
    missing_analysis = analyze_missing_data(df)
    print(missing_analysis)
    
    # 2. Visualize missing data
    print("\n2. Creating visualizations...")
    visualize_missing_data(df)
    print("Saved visualizations to ../data/")
    
    # 3. Simple imputation
    print("\n" + "=" * 70)
    print("3. SIMPLE IMPUTATION (MEAN)")
    print("=" * 70)
    df_mean = simple_imputation(df.copy(), strategy='mean')
    print(f"Missing values after imputation: {df_mean.isnull().sum().sum()}")
    
    # 4. KNN imputation
    print("\n" + "=" * 70)
    print("4. KNN IMPUTATION")
    print("=" * 70)
    df_knn = knn_imputation(df.copy(), n_neighbors=5)
    print(f"Missing values after KNN: {df_knn.isnull().sum().sum()}")
    
    # 5. Iterative imputation
    print("\n" + "=" * 70)
    print("5. ITERATIVE IMPUTATION (MICE)")
    print("=" * 70)
    df_mice = iterative_imputation(df.copy(), max_iter=10)
    print(f"Missing values after MICE: {df_mice.isnull().sum().sum()}")
    
    # 6. Add missing indicators
    print("\n" + "=" * 70)
    print("6. ADDING MISSING INDICATORS")
    print("=" * 70)
    df_with_indicators = add_missing_indicators(df.copy())
    print(f"New columns: {[col for col in df_with_indicators.columns if '_was_missing' in col]}")
    
    # 7. Compare methods
    print("\n" + "=" * 70)
    print("7. COMPARING METHODS")
    print("=" * 70)
    
    # For numerical comparison, let's look at 'age' column
    original_mean = df['age'].mean()
    print(f"Original mean age (excluding NaN): {original_mean:.2f}")
    print(f"Mean imputation: {df_mean['age'].mean():.2f}")
    print(f"KNN imputation: {df_knn['age'].mean():.2f}")
    print(f"MICE imputation: {df_mice['age'].mean():.2f}")
    
    # Save results
    df_mean.to_csv('../data/imputed_mean.csv', index=False)
    df_knn.to_csv('../data/imputed_knn.csv', index=False)
    df_mice.to_csv('../data/imputed_mice.csv', index=False)
    print("\nSaved imputed datasets to ../data/")


"""
KEY TAKEAWAYS:
==============

1. ALWAYS analyze missing data patterns first
2. Choose imputation method based on:
   - Data type (numerical vs categorical)
   - Missing percentage
   - Relationships between features
   - Computational resources

3. DECISION TREE:
   - <5% missing + large dataset → Drop rows
   - >50% missing in column → Drop column
   - Categorical data → Mode or create "Unknown" category
   - Numerical + independent features → Mean/Median
   - Numerical + correlated features → KNN or MICE
   - Time series → Forward fill or interpolation

4. Consider creating missing indicators for informative missingness

5. Validate imputation quality:
   - Compare distributions before/after
   - Check if relationships preserved
   - Test model performance with different methods

TYPES OF MISSING DATA:
======================

1. MCAR (Missing Completely At Random):
   - Missing values are random
   - No pattern or relationship
   - Safe to use any imputation method
   - Example: Random sensor failures

2. MAR (Missing At Random):
   - Missing values depend on observed data
   - Pattern exists but can be explained
   - Can impute using related features
   - Example: Young people don't report income

3. MNAR (Missing Not At Random):
   - Missing values depend on unobserved data
   - Systematic pattern
   - Hardest to handle
   - Example: High earners don't report income

BEST PRACTICES:
===============

1. Document your imputation strategy
2. Keep original data for comparison
3. Test multiple methods and compare
4. Consider domain knowledge
5. Validate with subject matter experts
6. Be transparent in reporting

COMMON MISTAKES:
================

1. Imputing before train-test split (data leakage!)
2. Using mean for skewed data (use median)
3. Ignoring why data is missing
4. Not validating imputation quality
5. Dropping too much data unnecessarily

NEXT STEPS:
===========
- Learn about outlier detection and handling
- Study data transformation techniques
- Understand feature scaling
- Practice with real-world messy datasets
"""
