"""
House Sales Price Prediction - DataCamp Practical Exam

This script contains all the tasks from the practical exam:
- Task 1: Missing values analysis
- Task 2: Data cleaning
- Task 3: Exploratory data analysis
- Task 4: Baseline model
- Task 5: Comparison model
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder


# ============================================================================
# TASK 1: Missing Values Analysis
# ============================================================================

def task1_missing_city():
    """
    Calculate the number of missing values in the city column.
    
    Returns:
        int: Number of missing values in the city column
    """
    # Read the data
    df = pd.read_csv('house_sales.csv')
    
    # Count missing values in city column
    # Missing values are represented as "--" in this dataset
    missing_city = (df['city'] == '--').sum() + df['city'].isnull().sum()
    
    print(f"Task 1 - Missing city values: {missing_city}")
    return missing_city


# ============================================================================
# TASK 2: Data Cleaning
# ============================================================================

def task2_clean_data():
    """
    Create a cleaned version of the dataframe following data quality criteria.
    
    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    # Read the data
    df = pd.read_csv('house_sales.csv')
    
    # Start with a copy
    clean_data = df.copy()
    
    # 1. city: Replace missing values (including "--") with "Unknown"
    clean_data['city'] = clean_data['city'].replace('--', 'Unknown')
    clean_data['city'] = clean_data['city'].fillna('Unknown')
    # Ensure only valid cities or Unknown
    valid_cities = ['Silvertown', 'Riverford', 'Teasdale', 'Poppleton', 'Unknown']
    clean_data['city'] = clean_data['city'].apply(lambda x: 'Unknown' if x not in valid_cities else x)
    
    # 2. sale_price: Remove missing entries
    clean_data = clean_data.dropna(subset=['sale_price'])
    
    # 3. sale_date: Replace missing values with 2023-01-01
    clean_data['sale_date'] = pd.to_datetime(clean_data['sale_date'], errors='coerce')
    clean_data['sale_date'] = clean_data['sale_date'].fillna(pd.Timestamp('2023-01-01'))
    clean_data['sale_date'] = clean_data['sale_date'].dt.strftime('%Y-%m-%d')
    clean_data['sale_date'] = clean_data['sale_date'].astype(str)
    
    # 4. months_listed: Replace missing values with mean, rounded to one decimal place
    mean_months = round(clean_data['months_listed'].mean(), 1)
    clean_data['months_listed'] = clean_data['months_listed'].fillna(mean_months)
    clean_data['months_listed'] = clean_data['months_listed'].round(1)
    
    # 5. bedrooms: Replace missing values with mean, rounded to nearest integer
    mean_bedrooms = round(clean_data['bedrooms'].mean())
    clean_data['bedrooms'] = clean_data['bedrooms'].fillna(mean_bedrooms)
    clean_data['bedrooms'] = clean_data['bedrooms'].astype(int)
    
    # 6. house_type: Clean and standardize values, replace missing with most common
    clean_data['house_type'] = clean_data['house_type'].replace({
        'Det.': 'Detached',
        'Semi': 'Semi-detached',
        'Terr.': 'Terraced'
    })
    house_type_mode = clean_data['house_type'].dropna().mode()
    most_common_type = house_type_mode[0] if len(house_type_mode) > 0 else 'Detached'
    clean_data['house_type'] = clean_data['house_type'].fillna(most_common_type)
    
    # 7. area: Clean the "sq.m." suffix and convert to numeric, replace missing with mean
    clean_data['area'] = clean_data['area'].astype(str).str.replace(' sq.m.', '', regex=False)
    clean_data['area'] = pd.to_numeric(clean_data['area'], errors='coerce')
    mean_area = round(clean_data['area'].mean(), 1)
    clean_data['area'] = clean_data['area'].fillna(mean_area)
    clean_data['area'] = clean_data['area'].round(1)
    clean_data['area'] = clean_data['area'].astype(float)
    
    # Ensure correct data types
    clean_data['house_id'] = clean_data['house_id'].astype(int)
    clean_data['sale_price'] = clean_data['sale_price'].astype(int)
    clean_data['months_listed'] = clean_data['months_listed'].astype(float)
    
    print("Task 2 - Data cleaning completed")
    print(f"Cleaned data shape: {clean_data.shape}")
    return clean_data


# ============================================================================
# TASK 3: Exploratory Data Analysis
# ============================================================================

def task3_price_by_rooms():
    """
    Produce a table showing average sale price and variance by number of bedrooms.
    
    Returns:
        pd.DataFrame: DataFrame with columns bedrooms, avg_price, var_price
    """
    # Read the data
    df = pd.read_csv('house_sales.csv')
    
    # Remove rows with missing sale_price or bedrooms before aggregation
    df_clean = df.dropna(subset=['sale_price', 'bedrooms'])
    
    # Aggregate numeric variable (sale_price) by categorical variable (bedrooms)
    price_by_rooms = df_clean.groupby('bedrooms')['sale_price'].agg(['mean', 'var']).reset_index()
    price_by_rooms.columns = ['bedrooms', 'avg_price', 'var_price']
    
    # Round to 1 decimal place
    price_by_rooms['avg_price'] = price_by_rooms['avg_price'].round(1)
    price_by_rooms['var_price'] = price_by_rooms['var_price'].round(1)
    
    # Ensure data types are correct
    price_by_rooms['bedrooms'] = price_by_rooms['bedrooms'].astype(int)
    price_by_rooms['avg_price'] = price_by_rooms['avg_price'].astype(float)
    price_by_rooms['var_price'] = price_by_rooms['var_price'].astype(float)
    
    print("Task 3 - Price by rooms analysis completed")
    print(price_by_rooms)
    return price_by_rooms


# ============================================================================
# TASK 4: Baseline Model
# ============================================================================

def task4_baseline_model():
    """
    Fit a baseline linear regression model to predict house sale prices.
    
    Returns:
        pd.DataFrame: DataFrame with house_id and predicted price
    """
    # Read training data
    train = pd.read_csv('train.csv')
    validation = pd.read_csv('validation.csv')
    
    # Prepare training data
    if train['area'].dtype == 'object':
        train['area'] = train['area'].astype(str).str.replace(' sq.m.', '', regex=False)
        train['area'] = pd.to_numeric(train['area'], errors='coerce')
    
    if validation['area'].dtype == 'object':
        validation['area'] = validation['area'].astype(str).str.replace(' sq.m.', '', regex=False)
        validation['area'] = pd.to_numeric(validation['area'], errors='coerce')
    
    # Encode categorical variables
    le_city = LabelEncoder()
    le_house_type = LabelEncoder()
    
    train['city_encoded'] = le_city.fit_transform(train['city'])
    train['house_type_encoded'] = le_house_type.fit_transform(train['house_type'])
    
    validation['city_encoded'] = validation['city'].apply(
        lambda x: le_city.transform([x])[0] if x in le_city.classes_ else 0
    )
    validation['house_type_encoded'] = validation['house_type'].apply(
        lambda x: le_house_type.transform([x])[0] if x in le_house_type.classes_ else 0
    )
    
    # Prepare features for baseline model
    X_train = train[['bedrooms', 'area', 'city_encoded', 'house_type_encoded']].fillna(0)
    y_train = train['sale_price']
    
    X_val = validation[['bedrooms', 'area', 'city_encoded', 'house_type_encoded']].fillna(0)
    
    # Fit baseline linear regression model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    predictions = model.predict(X_val)
    
    # Create result dataframe
    base_result = pd.DataFrame({
        'house_id': validation['house_id'],
        'price': predictions
    })
    
    # Ensure price is non-negative and rounded
    base_result['price'] = base_result['price'].clip(lower=0).round(0).astype(int)
    
    print("Task 4 - Baseline model completed")
    print(f"Predictions shape: {base_result.shape}")
    return base_result


# ============================================================================
# TASK 5: Comparison Model
# ============================================================================

def task5_comparison_model():
    """
    Fit a Gradient Boosting model with feature engineering to predict house sale prices.
    
    Returns:
        pd.DataFrame: DataFrame with house_id and predicted price
    """
    # Read training data
    train = pd.read_csv('train.csv')
    validation = pd.read_csv('validation.csv')
    
    # Prepare training data
    if train['area'].dtype == 'object':
        train['area'] = train['area'].astype(str).str.replace(' sq.m.', '', regex=False)
        train['area'] = pd.to_numeric(train['area'], errors='coerce')
    
    if validation['area'].dtype == 'object':
        validation['area'] = validation['area'].astype(str).str.replace(' sq.m.', '', regex=False)
        validation['area'] = pd.to_numeric(validation['area'], errors='coerce')
    
    # Convert sale_date to datetime and extract features
    train['sale_date'] = pd.to_datetime(train['sale_date'])
    train['year'] = train['sale_date'].dt.year
    train['month'] = train['sale_date'].dt.month
    train['day_of_year'] = train['sale_date'].dt.dayofyear
    
    validation['sale_date'] = pd.to_datetime(validation['sale_date'])
    validation['year'] = validation['sale_date'].dt.year
    validation['month'] = validation['sale_date'].dt.month
    validation['day_of_year'] = validation['sale_date'].dt.dayofyear
    
    # Encode categorical variables
    le_city = LabelEncoder()
    le_house_type = LabelEncoder()
    
    train['city_encoded'] = le_city.fit_transform(train['city'])
    train['house_type_encoded'] = le_house_type.fit_transform(train['house_type'])
    
    validation['city_encoded'] = validation['city'].apply(
        lambda x: le_city.transform([x])[0] if x in le_city.classes_ else 0
    )
    validation['house_type_encoded'] = validation['house_type'].apply(
        lambda x: le_house_type.transform([x])[0] if x in le_house_type.classes_ else 0
    )
    
    # Feature engineering: create interaction features
    train['area_per_bedroom'] = train['area'] / (train['bedrooms'] + 1)
    validation['area_per_bedroom'] = validation['area'] / (validation['bedrooms'] + 1)
    
    # Prepare features for comparison model
    feature_cols = ['bedrooms', 'area', 'city_encoded', 'house_type_encoded', 
                    'months_listed', 'year', 'month', 'day_of_year', 'area_per_bedroom']
    
    # Use training mean for both train and validation to avoid data leakage
    train_mean = train[feature_cols].mean()
    X_train = train[feature_cols].fillna(train_mean)
    y_train = train['sale_price']
    
    X_val = validation[feature_cols].fillna(train_mean)
    
    # Fit Gradient Boosting model
    model = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        min_samples_split=10,
        min_samples_leaf=4,
        subsample=0.8,
        random_state=42,
        loss='squared_error'
    )
    model.fit(X_train, y_train)
    
    # Make predictions
    predictions = model.predict(X_val)
    
    # Create result dataframe
    compare_result = pd.DataFrame({
        'house_id': validation['house_id'],
        'price': predictions
    })
    
    # Ensure price is non-negative and rounded
    compare_result['price'] = compare_result['price'].clip(lower=0).round(0).astype(int)
    
    print("Task 5 - Comparison model completed")
    print(f"Predictions shape: {compare_result.shape}")
    return compare_result


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Run all tasks sequentially."""
    print("=" * 70)
    print("House Sales Price Prediction - DataCamp Practical Exam")
    print("=" * 70)
    print()
    
    # Task 1
    missing_city = task1_missing_city()
    print()
    
    # Task 2
    clean_data = task2_clean_data()
    print()
    
    # Task 3
    price_by_rooms = task3_price_by_rooms()
    print()
    
    # Task 4
    base_result = task4_baseline_model()
    print()
    
    # Task 5
    compare_result = task5_comparison_model()
    print()
    
    print("=" * 70)
    print("All tasks completed successfully!")
    print("=" * 70)
    
    return {
        'missing_city': missing_city,
        'clean_data': clean_data,
        'price_by_rooms': price_by_rooms,
        'base_result': base_result,
        'compare_result': compare_result
    }


if __name__ == "__main__":
    results = main()

