"""
EXPLORATORY DATA ANALYSIS (EDA)
================================

WHAT IS EDA?
------------
The process of analyzing and visualizing data to:
- Understand data structure
- Find patterns and relationships
- Detect anomalies and outliers
- Test assumptions
- Generate hypotheses

WHY IS EDA CRITICAL?
--------------------
"Garbage in, garbage out"
- 80% of data science is understanding and preparing data
- EDA prevents building models on bad data
- Reveals insights that guide feature engineering
- Helps choose appropriate algorithms

EDA BEFORE MODELING - ALWAYS!
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


# ============================================================================
# CONCEPT 1: Understanding Data Structure
# ============================================================================

def basic_data_overview(df: pd.DataFrame):
    """
    First look at your data.
    
    QUESTIONS TO ANSWER:
    --------------------
    - How many rows and columns?
    - What are the data types?
    - Any missing values?
    - What's the memory usage?
    
    WHY THIS MATTERS:
    -----------------
    - Large datasets need different approaches
    - Wrong data types cause errors
    - Missing data needs handling
    - Memory issues affect performance
    """
    print("=" * 70)
    print("DATA OVERVIEW")
    print("=" * 70)
    
    print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print("\nColumn Information:")
    print(df.info())
    
    print("\nFirst Few Rows:")
    print(df.head())
    
    print("\nData Types:")
    print(df.dtypes.value_counts())
    
    print("\nMissing Values:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Percentage': missing_pct
    })
    print(missing_df[missing_df['Missing Count'] > 0])
    
    print("\nDuplicate Rows:")
    duplicates = df.duplicated().sum()
    print(f"  {duplicates} duplicate rows ({duplicates/len(df)*100:.2f}%)")


# ============================================================================
# CONCEPT 2: Descriptive Statistics
# ============================================================================
