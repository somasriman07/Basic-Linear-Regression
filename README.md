# Simple Machine Learning Project
This repository contains a simple machine learning project demonstrating dataset exploration, preprocessing, splitting, standardization, and linear regression training.
## Workflow
### 1. Check for Null Values
Before performing any analysis or modeling, we check if the dataset contains any null (missing) values to ensure data quality and determine if imputation is necessary:
```python
# Check for null values in each column
print(df.isnull().sum())
2. Understand Data Description
We inspect the dataset to understand what the data describes (features, range, distribution, data types, etc.):

python


# General information about the columns and data types
print(df.info())
# Summary statistics (mean, std, min, max, quartiles)
print(df.describe())
Preprocessing & Model Training
1. Dataset - Independent & Dependent Variables
We divide the dataset into:

Independent variables (
X
X / Features): The inputs used to predict the target.
Dependent variable (
y
y / Target): The value we want to predict.
python


# Assuming the last column is the target (dependent variable)
X = df.iloc[:, :-1]  # Independent variables
y = df.iloc[:, -1]   # Dependent variable (Target)
2. Train-Test Split
We split the dataset into training and testing sets (typically 80% train, 20% test) using sklearn.model_selection to evaluate model performance on unseen data:

python


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
3. Standardization of Dataset
Standardization scales features to have a mean of 0 and a standard deviation of 1.

NOTE

This is highly recommended for gradient descent-based and distance-based algorithms (like KNN, SVM, Linear Regression with Gradient Descent) to optimize the gradient descent search speed and ensure all features contribute equally.

python


from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
4. Train using Linear Regression
We initialize and fit the Linear Regression model to the scaled training data:

python


from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train_scaled, y_train)
