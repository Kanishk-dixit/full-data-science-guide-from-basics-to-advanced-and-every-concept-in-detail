# How to Use Your Own CSV Data

This guide shows you exactly where to make changes to use your own CSV file instead of the sample data.

## Quick Start

1. **Place your CSV file** in the `data/` folder
   ```
   data/
   ├── your_data.csv  ← Put your file here
   ├── sales_data.csv
   └── customer_data.csv
   ```

2. **Follow the changes below** based on what you want to do

---

## 📍 Where to Make Changes

### 1. DATA COLLECTION (01_data_collection/)

**File: `01_data_collection/file_formats.py`**

**Line 15-20:** Replace the sample data loading

```python
# BEFORE (sample data)
df = pd.read_csv('data/sales_data.csv')

# AFTER (your data)
df = pd.read_csv('data/your_data.csv')
```

**Common CSV loading options:**
```python
# If your CSV has no header
df = pd.read_csv('data/your_data.csv', header=None)

# If you want to use specific columns
df = pd.read_csv('data/your_data.csv', usecols=['col1', 'col2', 'col3'])

# If you have a different delimiter (e.g., semicolon)
df = pd.read_csv('data/your_data.csv', sep=';')

# If you have date columns
df = pd.read_csv('data/your_data.csv', parse_dates=['date_column'])

# If you have encoding issues
df = pd.read_csv('data/your_data.csv', encoding='utf-8')
```

---

### 2. DATA CLEANING (02_data_cleaning/)

**File: `02_data_cleaning/missing_values.py`**

**Line 20:** Load your data
```python
df = pd.read_csv('data/your_data.csv')
```

**Line 30-50:** Update column names to match YOUR columns
```python
# BEFORE
df['age'].fillna(df['age'].mean(), inplace=True)

# AFTER (use your actual column names)
df['your_column_name'].fillna(df['your_column_name'].mean(), inplace=True)
```

**File: `02_data_cleaning/outliers.py`**

**Line 20:** Load your data
```python
df = pd.read_csv('data/your_data.csv')
```

**Line 40:** Change column name
```python
# BEFORE
detect_outliers_iqr(df, 'price')

# AFTER
detect_outliers_iqr(df, 'your_numeric_column')
```

---

### 3. EXPLORATORY ANALYSIS (03_exploratory_analysis/)

**File: `03_exploratory_analysis/visualization.py`**

**Line 25:** Load your data
```python
df = pd.read_csv('data/your_data.csv')
```

**Line 50-100:** Update all column references
```python
# BEFORE
plt.hist(df['age'])

# AFTER
plt.hist(df['your_column'])
```

**File: `03_exploratory_analysis/statistical_analysis.py`**

**Line 20:** Load your data and update column names throughout

---

### 4. FEATURE ENGINEERING (04_feature_engineering/)

**File: `04_feature_engineering/feature_creation.py`**

**Line 30:** Load your data
```python
df = pd.read_csv('data/your_data.csv')
```

**Important:** Update feature creation based on YOUR columns
```python
# Example: If you have 'price' and 'quantity' columns
df['total'] = df['price'] * df['quantity']

# Example: If you have a 'date' column
df['date'] = pd.to_datetime(df['date'])
df['month'] = df['date'].dt.month
df['day_of_week'] = df['date'].dt.dayofweek
```

---

### 5. MACHINE LEARNING (05_machine_learning/)

**File: `05_machine_learning/supervised_learning.py`**

**Line 30:** Load your data
```python
df = pd.read_csv('data/your_data.csv')
```

**Line 40-50:** Define YOUR features and target
```python
# BEFORE
X = df[['feature1', 'feature2', 'feature3']]
y = df['target']

# AFTER (use your actual column names)
X = df[['your_feature1', 'your_feature2', 'your_feature3']]
y = df['your_target_column']
```

**Important considerations:**
- **Classification:** Target should be categorical (0/1, 'yes'/'no', etc.)
- **Regression:** Target should be numeric (price, age, score, etc.)

---

### 6. JUPYTER NOTEBOOKS (notebooks/)

**File: `notebooks/01_getting_started.ipynb`**

**Cell 3:** Load your data
```python
# BEFORE
df = pd.read_csv('../data/sales_data.csv')

# AFTER
df = pd.read_csv('../data/your_data.csv')
```

**Cell 4-10:** Update all column references to match your data

---

## 🎯 Complete Example Workflow

Let's say you have a file called `house_prices.csv` with these columns:
- `bedrooms`, `bathrooms`, `sqft`, `age`, `price`

### Step-by-Step Changes:

#### 1. Load Data
```python
# In any script
df = pd.read_csv('data/house_prices.csv')
```

#### 2. Explore Data
```python
# In 03_exploratory_analysis/
print(df.head())
print(df.info())
print(df.describe())
```

#### 3. Clean Data
```python
# In 02_data_cleaning/
# Handle missing values
df['bedrooms'].fillna(df['bedrooms'].median(), inplace=True)

# Remove outliers
from scipy import stats
z_scores = np.abs(stats.zscore(df['price']))
df = df[z_scores < 3]
```

#### 4. Create Features
```python
# In 04_feature_engineering/
df['price_per_sqft'] = df['price'] / df['sqft']
df['total_rooms'] = df['bedrooms'] + df['bathrooms']
df['age_category'] = pd.cut(df['age'], bins=[0, 5, 10, 20, 100], 
                             labels=['new', 'recent', 'old', 'very_old'])
```

#### 5. Build Model
```python
# In 05_machine_learning/
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Define features and target
X = df[['bedrooms', 'bathrooms', 'sqft', 'age']]
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Evaluate
score = model.score(X_test, y_test)
print(f"R² Score: {score:.4f}")
```

---

## 🔍 Quick Data Inspection

Before making changes, inspect your data:

```python
import pandas as pd

# Load your data
df = pd.read_csv('data/your_data.csv')

# Basic info
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nData types:\n", df.dtypes)
print("\nFirst few rows:\n", df.head())
print("\nMissing values:\n", df.isnull().sum())
print("\nBasic statistics:\n", df.describe())
```

---

## 📋 Checklist

Before running any script with your data:

- [ ] CSV file is in the `data/` folder
- [ ] Updated file path in the script
- [ ] Updated column names to match your data
- [ ] Checked data types (numeric vs categorical)
- [ ] Identified your target variable (for ML)
- [ ] Identified your feature columns (for ML)
- [ ] Handled missing values appropriately
- [ ] Scaled/encoded features if needed

---

## 🚨 Common Issues & Solutions

### Issue 1: "FileNotFoundError"
```python
# Solution: Check file path
import os
print(os.getcwd())  # Check current directory
print(os.listdir('data/'))  # List files in data folder
```

### Issue 2: "KeyError: 'column_name'"
```python
# Solution: Check actual column names
print(df.columns.tolist())
```

### Issue 3: Encoding errors
```python
# Solution: Try different encodings
df = pd.read_csv('data/your_data.csv', encoding='latin-1')
# or
df = pd.read_csv('data/your_data.csv', encoding='ISO-8859-1')
```

### Issue 4: Date parsing issues
```python
# Solution: Specify date format
df = pd.read_csv('data/your_data.csv', 
                 parse_dates=['date_column'],
                 date_format='%Y-%m-%d')
```

---

## 💡 Pro Tips

1. **Start with EDA:** Always run exploratory analysis first
   ```bash
   python 03_exploratory_analysis/visualization.py
   ```

2. **Use the helper functions:**
   ```python
   from utils.helpers import quick_eda
   quick_eda(df)
   ```

3. **Test on small sample first:**
   ```python
   df_sample = df.head(100)  # Test with 100 rows first
   ```

4. **Save processed data:**
   ```python
   df_cleaned.to_csv('data/your_data_cleaned.csv', index=False)
   ```

5. **Use Jupyter notebooks for experimentation:**
   - Copy `notebooks/01_getting_started.ipynb`
   - Rename it to `your_analysis.ipynb`
   - Experiment there before moving to scripts

---

## 📞 Need Help?

If you're stuck, check:
1. Column names: `print(df.columns.tolist())`
2. Data types: `print(df.dtypes)`
3. Missing values: `print(df.isnull().sum())`
4. Sample data: `print(df.head())`

---

## 🎓 Learning Path with Your Data

1. **Week 1:** Data loading and cleaning
   - Load your CSV
   - Handle missing values
   - Remove duplicates
   - Fix data types

2. **Week 2:** Exploratory analysis
   - Visualize distributions
   - Find correlations
   - Identify patterns

3. **Week 3:** Feature engineering
   - Create new features
   - Encode categorical variables
   - Scale numerical features

4. **Week 4:** Machine learning
   - Build baseline model
   - Tune hyperparameters
   - Evaluate performance

5. **Week 5:** Deployment
   - Save best model
   - Create API
   - Test predictions

---

**Remember:** The key is to replace column names and file paths. The logic and techniques remain the same! 🚀
