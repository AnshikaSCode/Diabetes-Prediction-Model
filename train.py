import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# 1) Load dataset
df = pd.read_csv("data/diabetes_simple.csv", sep='\t')


# 2) Separate features and label
X = df.drop(columns=['Diabetes'])
y = df['Diabetes']

# 3) Identify columns
numeric_cols = ["Age", "BMI", "Glucose"]
categorical_cols = ["Gender", "Smoker", "FamilyHistory"]

# --- One-Hot Encode categorical columns ---
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_cat = ohe.fit_transform(X[categorical_cols])

# --- Scale numeric columns ---
scaler = StandardScaler()
X_num = scaler.fit_transform(X[numeric_cols])

# 4) Combine processed features
X_final = np.hstack([X_num, X_cat])

# 5) Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y, test_size=0.2, stratify=y, random_state=42
)

# 6) Train logistic regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 7) Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("\nClassification Report:\n", classification_report(y_test, y_pred))