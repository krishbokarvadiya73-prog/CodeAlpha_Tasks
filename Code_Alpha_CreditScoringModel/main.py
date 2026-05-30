import pandas as pd
import numpy as np

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Save Model
import joblib

# -----------------------------------
# STEP 1: LOAD DATASET
# -----------------------------------

print("Loading dataset...")

data = pd.read_csv("data/credit_data.csv")

print("\nDataset:")
print(data.head())

# -----------------------------------
# STEP 2: CHECK MISSING VALUES
# -----------------------------------

print("\nMissing Values:")
print(data.isnull().sum())

# -----------------------------------
# STEP 3: FEATURE ENGINEERING
# -----------------------------------

# Debt-to-Income Ratio
data['DebtIncomeRatio'] = data['Debt'] / data['Income']

print("\nFeature Engineering Done!")

# -----------------------------------
# STEP 4: DEFINE FEATURES & TARGET
# -----------------------------------

X = data.drop("Target", axis=1)
y = data["Target"]

# -----------------------------------
# STEP 5: SPLIT DATA
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Size:", len(X_train))
print("Testing Size:", len(X_test))

# -----------------------------------
# STEP 6: FEATURE SCALING
# -----------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

print("\nFeature Scaling Completed!")

# -----------------------------------
# STEP 7: TRAIN MODELS
# -----------------------------------

# Logistic Regression
log_model = LogisticRegression()
log_model.fit(X_train, y_train)

# Decision Tree
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

print("\nModels Trained Successfully!")

# -----------------------------------
# STEP 8: PREDICTIONS
# -----------------------------------

log_preds = log_model.predict(X_test)
tree_preds = tree_model.predict(X_test)
rf_preds = rf_model.predict(X_test)

# -----------------------------------
# STEP 9: EVALUATION FUNCTION
# -----------------------------------

def evaluate_model(name, y_test, preds):

    print(f"\n{name} Results")
    print("-" * 40)

    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, preds))

# -----------------------------------
# STEP 10: EVALUATE ALL MODELS
# -----------------------------------

evaluate_model("Logistic Regression", y_test, log_preds)

evaluate_model("Decision Tree", y_test, tree_preds)

evaluate_model("Random Forest", y_test, rf_preds)

# -----------------------------------
# STEP 11: ROC-AUC SCORE
# -----------------------------------

rf_probs = rf_model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, rf_probs)

print("\nRandom Forest ROC-AUC:", roc_auc)

# -----------------------------------
# STEP 12: SAVE BEST MODEL
# -----------------------------------

joblib.dump(rf_model, "models/credit_model.pkl")

print("\nModel Saved Successfully!")
print("Saved at: models/credit_model.pkl")

# -----------------------------------
# STEP 13: TEST CUSTOM PREDICTION
# -----------------------------------

print("\nTesting Custom Prediction...")

# Example Customer Data
# Income, Debt, Age, LoanAmount,
# CreditScore, MissedPayments, DebtIncomeRatio


new_customer = pd.DataFrame({
    'Income': [20000],
    'Debt': [18000],
    'Age': [25],
    'LoanAmount': [22000],
    'CreditScore': [400],
    'MissedPayments': [7],
    'DebtIncomeRatio': [18000/20000]
})


new_customer_scaled = scaler.transform(new_customer)

# Predict
prediction = rf_model.predict(new_customer_scaled)

# Probability
probability = rf_model.predict_proba(new_customer_scaled)

print("\nPrediction Result:")

if prediction[0] == 1:
    print("Customer is CREDITWORTHY")
else:
    print("Customer is NOT CREDITWORTHY")

print("Probability:", probability)