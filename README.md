# House Sales - Practical Exam by DataCamp

[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=Jupyter)](workspace/notebook.ipynb)

## Project Overview

This project is a practical exam from DataCamp focused on predicting house sale prices for RealAgents, a real estate company. The goal is to optimize listing prices by predicting sale prices based on house characteristics, which helps decrease the time to sale.

## Problem Statement

RealAgents sells various types of houses in one metropolitan area. Some houses sell slowly and sometimes require lowering the price to find a buyer. To stay competitive, RealAgents wants to optimize listing prices by predicting the sale price of a house given its characteristics.

## Dataset

The dataset contains records of previous houses sold in the area with the following features:

| Column Name | Description | Data Type |
|-------------|-------------|-----------|
| house_id | Unique identifier for houses | Nominal |
| city | The city in which the house is located (Silvertown, Riverford, Teasdale, Poppleton) | Nominal |
| sale_price | The sale price of the house in whole dollars | Discrete |
| sale_date | The date of the last sale of the house | Discrete |
| months_listed | The number of months the house was listed on the market prior to its last sale | Continuous |
| bedrooms | The number of bedrooms in the house | Discrete |
| house_type | Type of house: Terraced, Semi-detached, or Detached | Ordinal |
| area | The area of the house in square meters | Continuous |

## Project Tasks

### Task 1: Missing Values Analysis
Calculate the number of missing values in the `city` column.

### Task 2: Data Cleaning
Create a cleaned version of the dataframe following specific data quality criteria:
- Replace missing city values with "Unknown"
- Remove rows with missing sale_price
- Replace missing sale_date with 2023-01-01
- Replace missing months_listed with mean (rounded to 1 decimal)
- Replace missing bedrooms with mean (rounded to nearest integer)
- Replace missing house_type with most common type
- Replace missing area with mean (rounded to 1 decimal)

### Task 3: Exploratory Data Analysis
Investigate whether the number of bedrooms is the biggest driver of house price by producing a table showing:
- Average sale price by number of bedrooms
- Variance of sale price by number of bedrooms

### Task 4: Baseline Model
Fit a baseline linear regression model to predict house sale prices using:
- Training data: `train.csv`
- Validation data: `validation.csv`
- Output: Predictions in `base_result` dataframe

### Task 5: Comparison Model
Fit a more sophisticated model (Gradient Boosting Regressor) with feature engineering:
- Date feature extraction (year, month, day_of_year)
- Interaction features (area_per_bedroom)
- Additional features (months_listed)
- Output: Predictions in `compare_result` dataframe

## Files Structure

```
.
├── README.md                 # Project documentation
├── requirements.txt         # Python dependencies
├── .gitignore               # Git ignore file
└── workspace/
    ├── notebook.ipynb       # Jupyter notebook with all tasks
    ├── house_sales_analysis.py  # Python script version of all tasks
    ├── house_sales.csv      # Original dataset
    ├── train.csv            # Training dataset
    └── validation.csv       # Validation dataset
```

## Technologies Used

- **Python**: Programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning models
  - LinearRegression (baseline model)
  - GradientBoostingRegressor (comparison model)
  - LabelEncoder (categorical encoding)

## Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn jupyter
```

### Running the Code

#### Option 1: Using Jupyter Notebook

1. Navigate to the workspace directory:
```bash
cd workspace
```

2. Start Jupyter Notebook:
```bash
jupyter notebook
```

3. Open `notebook.ipynb` and run all cells

#### Option 2: Using Python Script

1. Navigate to the workspace directory:
```bash
cd workspace
```

2. Run the Python script:
```bash
python house_sales_analysis.py
```

The script will execute all tasks sequentially and display the results.

## Model Performance

The project implements two models:
1. **Baseline Model**: Simple linear regression with basic features
2. **Comparison Model**: Gradient Boosting Regressor with feature engineering

The comparison model includes:
- Date-based features
- Interaction features
- More sophisticated algorithm (Gradient Boosting)

## Author

DataCamp Practical Exam

## License

This project is part of a DataCamp practical exam.

