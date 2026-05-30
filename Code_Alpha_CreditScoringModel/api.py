"""
Credit Scoring API - Flask Backend
====================================
Matches your main.py exactly:
  Features: Income, Debt, Age, LoanAmount, CreditScore, MissedPayments, DebtIncomeRatio
  Models:   Logistic Regression, Decision Tree, Random Forest
  Saved:    models/credit_model.pkl + models/scaler.pkl

Run:
  pip install flask flask-cors joblib scikit-learn pandas numpy
  python main.py          # train first
  python api.py           # then start API
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)
CORS(app, origins="*", supports_credentials=True)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE, "models", "credit_model.pkl")
SCALER_PATH = os.path.join(BASE, "models", "scaler.pkl")

try:
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("✅ Model and scaler loaded.")
except FileNotFoundError as e:
    print(f"❌ {e}. Run main.py first to train and save the model.")
    model = scaler = None


def get_suggestions(income, debt, age, loan, credit_score, missed):
    tips = []
    dti = debt / income if income > 0 else 0
    if credit_score < 500:
        tips.append("Your credit score is very low — pay bills on time to improve it gradually.")
    elif credit_score < 650:
        tips.append("Improve credit score above 650 for better approval chances.")
    if missed > 3:
        tips.append("Reduce missed payments — this is the biggest negative factor.")
    if dti > 0.5:
        tips.append("Your debt-to-income ratio is high. Pay down existing debt.")
    if loan > income * 1.5:
        tips.append("Loan amount is too high relative to income. Consider a smaller loan.")
    if age < 22:
        tips.append("Build credit history early with a small secured credit card.")
    return tips


@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "service": "Credit Scoring API",
        "version": "2.0",
        "status": "running",
        "model_loaded": model is not None,
        "features": ["Income","Debt","Age","LoanAmount","CreditScore","MissedPayments","DebtIncomeRatio"],
        "endpoints": {
            "GET  /health":  "Health check",
            "POST /predict": "Predict creditworthiness"
        }
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Run main.py first."}), 503

    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body provided."}), 400

    required = ["Income","Debt","Age","LoanAmount","CreditScore","MissedPayments"]
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        income   = float(data["Income"])
        debt     = float(data["Debt"])
        age      = float(data["Age"])
        loan     = float(data["LoanAmount"])
        cs       = float(data["CreditScore"])
        missed   = float(data["MissedPayments"])
        dti      = debt / income if income > 0 else 0

        # Build DataFrame exactly like your main.py
        customer = pd.DataFrame({
            "Income":          [income],
            "Debt":            [debt],
            "Age":             [age],
            "LoanAmount":      [loan],
            "CreditScore":     [cs],
            "MissedPayments":  [missed],
            "DebtIncomeRatio": [dti],
        })

        scaled      = scaler.transform(customer)
        prediction  = int(model.predict(scaled)[0])
        probability = model.predict_proba(scaled)[0]
        approval_prob = round(float(probability[1]) * 100, 1)

        # CIBIL-like score mapping
        credit_band = int(300 + (probability[1] * 600))

        if prediction == 1:
            verdict   = "Creditworthy ✅"
            risk      = "Low"
        else:
            verdict   = "Not Creditworthy ❌"
            risk      = "High" if approval_prob < 30 else "Medium"

        suggestions = get_suggestions(income, debt, age, loan, cs, missed)

        return jsonify({
            "prediction":      prediction,        # 1 or 0
            "verdict":         verdict,
            "credit_band":     credit_band,       # 300–900
            "approval_chance": approval_prob,     # %
            "risk_level":      risk,
            "debt_to_income":  round(dti, 4),
            "suggestions":     suggestions,
            "model":           type(model).__name__,
            "probabilities": {
                "not_creditworthy": round(float(probability[0]) * 100, 1),
                "creditworthy":     round(float(probability[1]) * 100, 1),
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting Credit Scoring API → http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
