import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- TASK 1: Create Synthetic Dataset & Build Model ---

# Set seed for reproducibility
np.random.seed(42)

# Generate synthetic data (60 records)
n_samples = 60
area_sqft = np.random.randint(800, 3500, n_samples)
num_bedrooms = np.random.randint(1, 6, n_samples)
age_years = np.random.randint(0, 30, n_samples)

# Create a target column with some noise: price_lakhs
# Logic: Base price + (area * 0.05) + (bedrooms * 5) - (age * 0.3) + noise
price_lakhs = 10 + (area_sqft * 0.04) + (num_bedrooms * 6) - (age_years * 0.5) + np.random.normal(0, 5, n_samples)

df = pd.DataFrame({
    'area_sqft': area_sqft,
    'num_bedrooms': num_bedrooms,
    'age_years': age_years,
    'price_lakhs': price_lakhs
})

# Prepare Features (X) and Target (y)
X = df[['area_sqft', 'num_bedrooms', 'age_years']]
y = df['price_lakhs']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build Multiple Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Output Task 1 Results
print("--- TASK 1 RESULTS ---")
print(f"Intercept: {model.intercept_:.2f}")
coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print(coefficients)

y_pred = model.predict(X_test)
comparison = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred}).head(5)
print("\nFirst 5 Actual vs. Predicted values:")
print(comparison)

# --- TASK 2: Evaluation Metrics ---

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- TASK 2 RESULTS ---")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R-Squared: {r2:.2f}")

"""
COMMENTARY ON TASK 2:
MAE shows the average absolute error (in Lakhs); RMSE penalizes larger errors more 
heavily than MAE, providing a sense of outlier impact; R² indicates that 
approximately {r2*100:.1f}% of the variance in house prices is explained by the model.
"""

# --- TASK 3: Residuals Analysis ---

residuals = y_test - y_pred

plt.figure(figsize=(8, 5))
plt.hist(residuals, bins=10, edgecolor='black', color='skyblue')
plt.title('Histogram of Residuals')
plt.xlabel('Residual Value (Actual - Predicted)')
plt.ylabel('Frequency')
plt.show()

"""
COMMENTARY ON TASK 3:
A residual is the difference between the actual observed value and the value 
predicted by the model. If the histogram follows a normal distribution (bell-shaped) 
centered around zero, it suggests the model's errors are random and that the 
linear regression assumptions are well-met.
"""