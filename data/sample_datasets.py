"""
Sample Datasets Generator
==========================
Generate sample datasets for practice.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sales_data(n_samples=1000):
    """Generate sample e-commerce sales data"""
    np.random.seed(42)
    
    dates = pd.date_range('2023-01-01', periods=n_samples, freq='H')
    
    data = {
        'date': dates,
        'product_id': np.random.randint(1, 50, n_samples),
        'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books'], n_samples),
        'price': np.random.uniform(10, 500, n_samples).round(2),
        'quantity': np.random.randint(1, 10, n_samples),
        'customer_age': np.random.randint(18, 70, n_samples),
        'customer_gender': np.random.choice(['M', 'F'], n_samples),
        'payment_method': np.random.choice(['Credit Card', 'PayPal', 'Cash'], n_samples)
    }
    
    df = pd.DataFrame(data)
    df['total_amount'] = df['price'] * df['quantity']
    
    df.to_csv('data/sales_data.csv', index=False)
    print(f"✅ Generated sales_data.csv with {n_samples} records")
    return df


def generate_customer_data(n_samples=500):
    """Generate sample customer data"""
    np.random.seed(42)
    
    data = {
        'customer_id': range(1, n_samples + 1),
        'age': np.random.randint(18, 80, n_samples),
        'income': np.random.normal(50000, 20000, n_samples).round(2),
        'credit_score': np.random.randint(300, 850, n_samples),
        'years_employed': np.random.randint(0, 40, n_samples),
        'num_credit_cards': np.random.randint(0, 10, n_samples),
        'loan_approved': np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
    }
    
    df = pd.DataFrame(data)
    df.to_csv('data/customer_data.csv', index=False)
    print(f"✅ Generated customer_data.csv with {n_samples} records")
    return df


def generate_time_series_data(n_days=365):
    """Generate sample time series data"""
    np.random.seed(42)
    
    dates = pd.date_range('2023-01-01', periods=n_days, freq='D')
    
    # Create trend + seasonality + noise
    trend = np.linspace(100, 200, n_days)
    seasonality = 20 * np.sin(2 * np.pi * np.arange(n_days) / 365)
    noise = np.random.normal(0, 10, n_days)
    
    data = {
        'date': dates,
        'value': trend + seasonality + noise
    }
    
    df = pd.DataFrame(data)
    df.to_csv('data/time_series_data.csv', index=False)
    print(f"✅ Generated time_series_data.csv with {n_days} records")
    return df


if __name__ == "__main__":
    print("Generating sample datasets...\n")
    generate_sales_data()
    generate_customer_data()
    generate_time_series_data()
    print("\n✅ All datasets generated in data/ folder")
