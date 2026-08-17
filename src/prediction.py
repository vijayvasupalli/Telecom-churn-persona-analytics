# Real-time customer churn predictor class

import os
import joblib
import pandas as pd
import numpy as np


class ChurnPredictor:
    def __init__(self, model_path="models/churn_model.pkl", pipeline_path="models/preprocessing_pipeline.pkl"):
        self.model_path = model_path
        self.pipeline_path = pipeline_path
        self.model = None
        self.pipeline = None
        self._load_artifacts()

    def _load_artifacts(self):
        if not os.path.exists(self.model_path) or not os.path.exists(self.pipeline_path):
            raise FileNotFoundError("Model or Pipeline files not found. Run model training script first.")
        self.model = joblib.load(self.model_path)
        self.pipeline = joblib.load(self.pipeline_path)

    def predict_customer(self, customer_dict):
        # Convert dictionary to single-row DataFrame and transform
        try:
            input_df = pd.DataFrame([customer_dict])
            transformed_input = self.pipeline.transform(input_df)

            # Predict binary output and churn probability
            pred_class = int(self.model.predict(transformed_input)[0])
            churn_prob = float(self.model.predict_proba(transformed_input)[0][1])
            prob_pct = round(churn_prob * 100, 2)

            # Categorize Risk Level
            if prob_pct < 35.0:
                risk_level = "Low Risk"
                risk_color = "green"
            elif prob_pct <= 65.0:
                risk_level = "Medium Risk"
                risk_color = "orange"
            else:
                risk_level = "High Risk"
                risk_color = "red"

            explanation_points = self._generate_explanation(customer_dict, prob_pct)

            return {
                "prediction": "Yes (Likely to Churn)" if pred_class == 1 else "No (Likely to Stay)",
                "churn_binary": pred_class,
                "churn_probability": prob_pct,
                "risk_level": risk_level,
                "risk_color": risk_color,
                "explanation_points": explanation_points
            }
        except Exception as e:
            return {
                "error": True,
                "message": f"Prediction error: {str(e)}"
            }

    def _generate_explanation(self, input_dict, prob_pct):
        # Build practical risk points based on key feature indicators
        reasons = []

        contract = str(input_dict.get("Contract", ""))
        tenure = float(input_dict.get("tenure", 0))
        tech_support = str(input_dict.get("TechSupport", ""))
        internet_service = str(input_dict.get("InternetService", ""))
        monthly_charges = float(input_dict.get("MonthlyCharges", 0))
        payment_method = str(input_dict.get("PaymentMethod", ""))

        if "Month-to-month" in contract:
            reasons.append("Month-to-month contract carries no long-term commitment, increasing churn risk.")
        if tenure <= 12:
            reasons.append(f"Short customer tenure ({int(tenure)} months) places subscriber in high-risk onboarding phase.")
        if "No" in tech_support:
            reasons.append("Lack of Tech Support correlates with higher dissatisfaction when issues arise.")
        if "Fiber optic" in internet_service and monthly_charges > 70:
            reasons.append(f"High monthly charge (${monthly_charges:.2f}) on Fiber Optic increases price sensitivity.")
        if "Electronic check" in payment_method:
            reasons.append("Electronic check payments show higher churn rates compared to automated billing.")

        if not reasons:
            reasons.append("Subscriber displays strong retention indicators (long contract, automatic billing, active support).")

        return reasons


if __name__ == "__main__":
    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.70,
        "TotalCharges": 151.65
    }

    predictor = ChurnPredictor()
    res = predictor.predict_customer(sample_customer)
    print("Test Prediction:", res["prediction"], "| Risk:", res["risk_level"])
