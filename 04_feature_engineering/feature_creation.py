"""
Feature Engineering - Feature Creation
======================================
Creating new features from existing data to improve model performance.

WHY Feature Engineering?
- Raw data rarely contains all the information in the best format
- Good features can make simple models outperform complex ones
- Domain knowledge + creativity = powerful features
"""

import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import PolynomialFeatures

# ============================================================================
# 1. MATHEMATICAL TRANSFORMATIONS
# ============================================================================

def create_mathematical_features(df):
    """Create features using mathematical operations"""
    
    # Example: E-commerce dataset
    data = {
        'price': [100, 200, 150, 300],
        'quantity': [2, 1, 3, 2],
        'discount_percent': [10, 20, 15, 5]
    }
    df = pd.DataFrame(data)
    
    # Basic arithmetic
    df['total_amount'] = df['price'] * df['quantity']
    df['discount_amount'] = df['total_amount'] * (df['discount_percent'] / 100)
    df['final_amount'] = df['total_amount'] - df['discount_amount']
    
    # Ratios and proportions
    df['price_per_unit'] = df['total_amount'] / df['quantity']
    df['discount_ratio'] = df['discount_amount'] / df['total_amount']
    
    # Logarithmic transformations (for skewed data)
    df['log_price'] = np.log1p(df['price'])  # log1p = log(1 + x), handles zeros
    
    # Square root (for count data)
    df['sqrt_quantity'] = np.sqrt(df['quantity'])
    
    # Power transformations
    df['price_squared'] = df['price'] ** 2
    
    print("Mathematical Features:")
    print(df.head())
    return df


# ============================================================================
# 2. DATETIME FEATURES
# ============================================================================

def create_datetime_features(df):
    """Extract features from datetime columns"""
    
    # Sample data
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    df = pd.DataFrame({'date': dates})
    
    # Convert to datetime if needed
    df['date'] = pd.to_datetime(df['date'])
    
    # Extract components
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['day_of_week'] = df['date'].dt.dayofweek  # Monday=0, Sunday=6
    df['day_name'] = df['date'].dt.day_name()
    df['week_of_year'] = df['date'].dt.isocalendar().week
    df['quarter'] = df['date'].dt.quarter
    
    # Boolean features
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
    df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
    
    # Cyclical encoding (important for ML models)
    # Day of week as sine/cosine to capture cyclical nature
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Month as sine/cosine
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    print("\nDatetime Features:")
    print(df.head(10))
    return df


# ============================================================================
# 3. TEXT FEATURES
# ============================================================================

def create_text_features(df):
    """Extract features from text data"""
    
    # Sample text data
    data = {
        'text': [
            'Great product! Highly recommend.',
            'Terrible quality. Do not buy!!!',
            'OK, nothing special',
            'AMAZING!!! Best purchase ever :)'
        ]
    }
    df = pd.DataFrame(data)
    
    # Length features
    df['text_length'] = df['text'].str.len()
    df['word_count'] = df['text'].str.split().str.len()
    df['avg_word_length'] = df['text_length'] / df['word_count']
    
    # Character features
    df['uppercase_count'] = df['text'].str.count(r'[A-Z]')
    df['exclamation_count'] = df['text'].str.count('!')
    df['question_count'] = df['text'].str.count(r'\?')
    df['punctuation_count'] = df['text'].str.count(r'[^\w\s]')
    
    # Sentiment indicators
    df['has_positive_words'] = df['text'].str.contains('great|amazing|best|recommend', case=False).astype(int)
    df['has_negative_words'] = df['text'].str.contains('terrible|bad|worst|not', case=False).astype(int)
    
    print("\nText Features:")
    print(df)
    return df


# ============================================================================
# 4. AGGREGATION FEATURES
# ============================================================================

def create_aggregation_features():
    """Create features by aggregating data"""
    
    # Sample transaction data
    data = {
        'customer_id': [1, 1, 1, 2, 2, 3],
        'transaction_amount': [100, 200, 150, 300, 250, 400],
        'transaction_date': pd.date_range('2024-01-01', periods=6, freq='D')
    }
    df = pd.DataFrame(data)
    
    # Group-level statistics
    customer_stats = df.groupby('customer_id').agg({
        'transaction_amount': ['sum', 'mean', 'std', 'min', 'max', 'count']
    }).reset_index()
    
    # Flatten column names
    customer_stats.columns = ['customer_id', 'total_spent', 'avg_transaction', 
                              'std_transaction', 'min_transaction', 
                              'max_transaction', 'transaction_count']
    
    # Merge back to original dataframe
    df = df.merge(customer_stats, on='customer_id', how='left')
    
    # Relative features
    df['transaction_vs_avg'] = df['transaction_amount'] / df['avg_transaction']
    df['transaction_vs_max'] = df['transaction_amount'] / df['max_transaction']
    
    print("\nAggregation Features:")
    print(df)
    return df


# ============================================================================
# 5. INTERACTION FEATURES
# ============================================================================

def create_interaction_features():
    """Create features by combining multiple features"""
    
    # Sample housing data
    data = {
        'bedrooms': [3, 4, 2, 5],
        'bathrooms': [2, 3, 1, 4],
        'square_feet': [1500, 2000, 1000, 2500],
        'age_years': [10, 5, 20, 2]
    }
    df = pd.DataFrame(data)
    
    # Manual interactions
    df['bed_bath_ratio'] = df['bedrooms'] / df['bathrooms']
    df['sqft_per_bedroom'] = df['square_feet'] / df['bedrooms']
    df['total_rooms'] = df['bedrooms'] + df['bathrooms']
    
    # Polynomial features (automated interactions)
    poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
    interactions = poly.fit_transform(df[['bedrooms', 'bathrooms']])
    
    # Get feature names
    feature_names = poly.get_feature_names_out(['bedrooms', 'bathrooms'])
    interactions_df = pd.DataFrame(interactions, columns=feature_names)
    
    print("\nInteraction Features:")
    print(pd.concat([df, interactions_df], axis=1))
    return df


# ============================================================================
# 6. BINNING / DISCRETIZATION
# ============================================================================

def create_binned_features():
    """Convert continuous features into categorical bins"""
    
    # Sample age data
    data = {'age': [25, 35, 45, 55, 65, 75, 18, 22, 60, 70]}
    df = pd.DataFrame(data)
    
    # Equal-width binning
    df['age_bin_equal'] = pd.cut(df['age'], bins=3, labels=['Young', 'Middle', 'Senior'])
    
    # Custom bins
    bins = [0, 18, 30, 50, 100]
    labels = ['Teen', 'Young Adult', 'Adult', 'Senior']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)
    
    # Quantile-based binning (equal frequency)
    df['age_quartile'] = pd.qcut(df['age'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    
    print("\nBinned Features:")
    print(df)
    return df


# ============================================================================
# 7. LAG FEATURES (Time Series)
# ============================================================================

def create_lag_features():
    """Create lagged features for time series"""
    
    # Sample sales data
    dates = pd.date_range('2024-01-01', periods=10, freq='D')
    data = {
        'date': dates,
        'sales': [100, 120, 115, 130, 125, 140, 135, 150, 145, 160]
    }
    df = pd.DataFrame(data)
    
    # Lag features (previous values)
    df['sales_lag_1'] = df['sales'].shift(1)  # Yesterday
    df['sales_lag_7'] = df['sales'].shift(7)  # Last week
    
    # Rolling statistics
    df['sales_rolling_mean_3'] = df['sales'].rolling(window=3).mean()
    df['sales_rolling_std_3'] = df['sales'].rolling(window=3).std()
    
    # Difference features
    df['sales_diff_1'] = df['sales'].diff(1)  # Change from yesterday
    df['sales_pct_change'] = df['sales'].pct_change(1)  # Percentage change
    
    print("\nLag Features:")
    print(df)
    return df


# ============================================================================
# 8. DOMAIN-SPECIFIC FEATURES
# ============================================================================

def create_domain_features():
    """Create features based on domain knowledge"""
    
    # Example: Credit card transactions
    data = {
        'transaction_amount': [50, 5000, 25, 10000, 100],
        'transaction_hour': [14, 3, 10, 23, 8],
        'merchant_category': ['grocery', 'electronics', 'gas', 'jewelry', 'restaurant']
    }
    df = pd.DataFrame(data)
    
    # Fraud indicators (domain knowledge)
    df['is_large_transaction'] = (df['transaction_amount'] > 1000).astype(int)
    df['is_unusual_hour'] = df['transaction_hour'].isin([0, 1, 2, 3, 4, 5]).astype(int)
    df['is_high_risk_category'] = df['merchant_category'].isin(['electronics', 'jewelry']).astype(int)
    
    # Risk score (combining multiple indicators)
    df['fraud_risk_score'] = (
        df['is_large_transaction'] * 3 +
        df['is_unusual_hour'] * 2 +
        df['is_high_risk_category'] * 2
    )
    
    print("\nDomain-Specific Features:")
    print(df)
    return df


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("FEATURE ENGINEERING - FEATURE CREATION")
    print("=" * 80)
    
    # Run all examples
    create_mathematical_features(pd.DataFrame())
    create_datetime_features(pd.DataFrame())
    create_text_features(pd.DataFrame())
    create_aggregation_features()
    create_interaction_features()
    create_binned_features()
    create_lag_features()
    create_domain_features()
    
    print("\n" + "=" * 80)
    print("KEY TAKEAWAYS:")
    print("=" * 80)
    print("""
    1. Feature engineering is often more important than model selection
    2. Domain knowledge helps create meaningful features
    3. Try different transformations: log, sqrt, polynomial
    4. Create interactions between features
    5. Extract components from datetime and text
    6. Use aggregations for group-level insights
    7. Cyclical encoding for periodic features (day, month)
    8. Always validate new features improve model performance
    """)
