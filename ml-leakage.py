import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

from sklearn.tree import DecisionTreeClassifier
import pandas as pd

#TASK 1

#Generate synthetic dataset
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

#INCORRECT APPROACH: Scale entire dataset BEFORE splitting
scaler = StandardScaler()
X_scaled_leaked = scaler.fit_transform(X)

#Split the pre-scaled data
X_train, X_test, y_train, y_test = train_test_split(X_scaled_leaked, y, test_size=0.2, random_state=42)

#Train Logistic Regression
model_leaked = LogisticRegression()
model_leaked.fit(X_train, y_train)

#Report Accuracy
train_acc = accuracy_score(y_train, model_leaked.predict(X_train))
test_acc = accuracy_score(y_test, model_leaked.predict(X_test))

print(f"Task 1 - Leaked Model Train Accuracy: {train_acc:.4f}")
print(f"Task 1 - Leaked Model Test Accuracy: {test_acc:.4f}")

#TASK 2
# Split RAW data first
X_train_raw, X_test_raw, y_train_fix, y_test_fix = train_test_split(X, y, test_size=0.2, random_state=42)

# Define Pipeline (Scaler + Model)
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression())
])

# Run 5-fold cross-validation on the training set
cv_scores = cross_val_score(pipeline, X_train_raw, y_train_fix, cv=5)

print(f"Task 2 - Mean CV Accuracy: {cv_scores.mean():.4f}")
print(f"Task 2 - CV Standard Deviation: {cv_scores.std():.4f}")

#TASK 3

depths = [1, 5, 20]
results = []

for d in depths:
    # We use raw data because trees don't strictly require scaling, 
    # but we follow the split from Task 2 for consistency.
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(X_train_raw, y_train_fix)
    
    tr_acc = accuracy_score(y_train_fix, dt.predict(X_train_raw))
    ts_acc = accuracy_score(y_test_fix, dt.predict(X_test_raw))
    
    results.append({"Max Depth": d, "Train Accuracy": tr_acc, "Test Accuracy": ts_acc})

# Display Results
df_results = pd.DataFrame(results)
print("\nTask 3 - Decision Tree Experiment Results:")
print(df_results)