"""
Feature Engineering - Encoding & Scaling
=========================================
Transforming categorical and numerical features for machine learning models.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, 
    LabelEncoder, OneHotEncoder, OrdinalEncoder
)
from sklearn.compose import ColumnTransformer
from category_encoders import TargetEncoder, BinaryEncoder
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. CATEGORICAL ENCODING
# ============================================================================

def label_encoding_example():
    """Label Encoding: Convert categories to numbers (0, 1, 2, ...)"""
    print("\n1. LABEL ENCODING")
    print("-" * 60)
    
    data = {'color': ['red', 'blue', 'green', 'blue', 'red', 'green']}
    df = pd.DataFrame(data)
    
    le = LabelEncoder()
    df['color_encoded'] = le.fit_transform(df['color'])
    
    print(df)
    print(f"\nMapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    print("\n⚠️  Use only for ordinal data or tree-based models!")


def onehot_encoding_example():
    """One-Hot Encoding: Create binary columns for each category"""
    print("\n2. ONE-HOT ENCODING")
    print("-" * 60)
    
    data = {'city': ['NYC', 'LA', 'Chicago', 'NYC', 'LA']}
    df = pd.DataFrame(data)
    
    # Method 1: pandas get_dummies
    df_encoded = pd.get_dummies(df, columns=['city'], prefix='city')
    print("Using pd.get_dummies():")
    print(df_encoded)
    
    # Method 2: sklearn OneHotEncoder
    encoder = OneHotEncoder(sparse_output=False, drop='first')  # drop first to avoid multicollinearity
    encoded = encoder.fit_transform(df[['city']])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out())
    
    print("\nUsing OneHotEncoder (drop first):")
    print(encoded_df)


def ordinal_encoding_example():
    """Ordinal Encoding: For ordered categories"""
    print("\n3. ORDINAL ENCODING")
    print("-" * 60)
    
    data = {'education': ['High School', 'Bachelor', 'Master', 'PhD', 'Bachelor']}
    df = pd.DataFrame(data)
    
    # Define order
    education_order = ['High School', 'Bachelor', 'Master', 'PhD']
    
    encoder = OrdinalEncoder(categories=[education_order])
    df['education_encoded'] = encoder.fit_transform(df[['education']])
    
    print(df)
    print("\n✅ Use when categories have natural order")


def target_encoding_example():
    """Target Encoding: Replace category with target mean"""
    print("\n4. TARGET ENCODING")
    print("-" * 60)
    
    data = {
        'city': ['NYC', 'LA', 'NYC', 'Chicago', 'LA', 'NYC', 'Chicago'],
        'price': [500, 300, 550, 200, 280, 520, 210]
    }
    df = pd.DataFrame(data)
    
    encoder = TargetEncoder()
    df['city_encoded'] = encoder.fit_transform(df['city'], df['price'])
    
    print(df)
    print("\n✅ Good for high-cardinality features")
    print("⚠️  Risk of overfitting - use with cross-validation")


# ============================================================================
# 2. NUMERICAL SCALING
# ============================================================================

def standard_scaling_example():
    """StandardScaler: Mean=0, Std=1"""
    print("\n5. STANDARD SCALING (Z-score normalization)")
    print("-" * 60)
    
    data = {'age': [25, 30, 35, 40, 45, 50]}
    df = pd.DataFrame(data)
    
    scaler = StandardScaler()
    df['age_scaled'] = scaler.fit_transform(df[['age']])
    
    print(df)
    print(f"\nMean: {df['age_scaled'].mean():.10f}")
    print(f"Std: {df['age_scaled'].std():.2f}")
    print("\n✅ Use for: Linear models, Neural networks, SVM")


def minmax_scaling_example():
    """MinMaxScaler: Scale to [0, 1] range"""
    print("\n6. MIN-MAX SCALING")
    print("-" * 60)
    
    data = {'salary': [30000, 50000, 70000, 90000, 120000]}
    df = pd.DataFrame(data)
    
    scaler = MinMaxScaler()
    df['salary_scaled'] = scaler.fit_transform(df[['salary']])
    
    print(df)
    print(f"\nMin: {df['salary_scaled'].min()}")
    print(f"Max: {df['salary_scaled'].max()}")
    print("\n✅ Use when you need bounded range [0, 1]")


def robust_scaling_example():
    """RobustScaler: Uses median and IQR (robust to outliers)"""
    print("\n7. ROBUST SCALING")
    print("-" * 60)
    
    data = {'income': [40000, 45000, 50000, 55000, 1000000]}  # Last value is outlier
    df = pd.DataFrame(data)
    
    scaler = RobustScaler()
    df['income_scaled'] = scaler.fit_transform(df[['income']])
    
    print(df)
    print("\n✅ Use when data has outliers")


# ============================================================================
# 3. COMPLETE PIPELINE
# ============================================================================

def complete_pipeline_example():
    """Complete preprocessing pipeline"""
    print("\n8. COMPLETE PREPROCESSING PIPELINE")
    print("-" * 60)
    
    # Sample dataset
    data = {
        'age': [25, 30, 35, 40, 45],
        'salary': [50000, 60000, 75000, 90000, 120000],
        'city': ['NYC', 'LA', 'Chicago', 'NYC', 'LA'],
        'education': ['Bachelor', 'Master', 'Bachelor', 'PhD', 'Master']
    }
    df = pd.DataFrame(data)
    
    print("Original data:")
    print(df)
    
    # Define transformers
    numeric_features = ['age', 'salary']
    categorical_features = ['city', 'education']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
        ])
    
    # Transform
    transformed = preprocessor.fit_transform(df)
    
    # Get feature names
    feature_names = (numeric_features + 
                    list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)))
    
    result_df = pd.DataFrame(transformed, columns=feature_names)
    
    print("\nTransformed data:")
    print(result_df)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("ENCODING & SCALING TECHNIQUES")
    print("=" * 80)
    
    label_encoding_example()
    onehot_encoding_example()
    ordinal_encoding_example()
    target_encoding_example()
    standard_scaling_example()
    minmax_scaling_example()
    robust_scaling_example()
    complete_pipeline_example()
    
    print("\n" + "=" * 80)
    print("QUICK REFERENCE:")
    print("=" * 80)
    print("""
    ENCODING:
    - Label Encoding: Tree models, ordinal data
    - One-Hot: Linear models, low cardinality (<10 categories)
    - Target Encoding: High cardinality, tree models
    - Ordinal: When categories have natural order
    
    SCALING:
    - StandardScaler: Most common, for linear models/neural nets
    - MinMaxScaler: When you need [0,1] range
    - RobustScaler: When you have outliers
    - No scaling: Tree-based models (Random Forest, XGBoost)
    """)
