# Telecom Customer Churn & Persona Intelligence

An end-to-end Machine Learning project to predict telecom subscriber churn and segment customers into behavioral personas using the IBM Telco Customer Churn dataset (7,043 customer accounts).

🚀 **Live Interactive Web Dashboard**: [https://telecom-churn-persona-analytics-qwrjnhd32t3jvyvbs9agp6.streamlit.app/](https://telecom-churn-persona-analytics-qwrjnhd32t3jvyvbs9agp6.streamlit.app/)

---

## 🎯 Key Highlights

- **Live Deployed App**: Hosted on Streamlit Cloud with real-time churn prediction form, risk scoring, and interactive charts.
- **Supervised Model**: Trained a `DecisionTreeClassifier` with `max_depth=5` and class balancing to prevent overfitting.
- **High Recall Score**: Achieved **80.8% Recall** on unseen test data, successfully catching 8 out of 10 actual churners.
- **Unsupervised Personas**: Segmented customer accounts into 3 distinct personas via **K-Means Clustering** (justified by Elbow Method & Silhouette Scores).
- **Interactive UI**: Built a 9-page **Streamlit** dashboard for real-time customer churn prediction, interactive EDA charts, and business recommendations.

---

## 📁 Repository Structure

```
telecom-churn-project/
├── data/
│   └── telco_customer_churn.csv        # IBM Telco Churn Dataset
├── models/
│   ├── churn_model.pkl                 # DecisionTree classifier model
│   └── preprocessing_pipeline.pkl      # One-Hot Encoding & Scaler pipeline
├── notebooks/
│   └── telecom_churn_analysis.ipynb    # Exploratory Jupyter notebook
├── src/
│   ├── data_preprocessing.py           # Data loading, coercion & preprocessor setup
│   ├── model_training.py               # Model training & metrics evaluation
│   ├── clustering.py                   # K-Means clustering & persona summary
│   └── prediction.py                   # Inference engine & risk explanations
├── app.py                              # Interactive Streamlit dashboard
├── requirements.txt                    # Python dependencies
└── README.md                           # Documentation
```

---

## 📊 Model Performance Summary

- **Train Accuracy**: 73.66%
- **Test Accuracy**: 73.60% *(No overfitting)*
- **Recall**: **80.75%** *(Catches actual churners)*
- **Precision**: 50.17%
- **F1 Score**: 61.89%

> **Why Recall Matters**: In subscription telecom models, losing an existing customer (False Negative) costs permanent revenue. Offering a retention perk to a loyal customer (False Positive) is far cheaper. Therefore, we prioritize **Recall**.

---

## 👥 Customer Personas (K-Means, K=3)

1. **Budget New Customers**: Short tenure (13–29 mos), low monthly spend (~$26/mo), **12.3% churn rate**.
2. **High-Value Long-Term Champions**: Long tenure (~58 mos), high monthly spend (~$89/mo), **15.4% churn rate**.
3. **High-Risk New High-Spenders**: Short tenure (~13 mos), high monthly spend (~$75/mo), **47.1% churn rate**.

---

## 🌐 Live Application & Local Setup

### Live App Link
👉 Try the live interactive dashboard: [https://telecom-churn-persona-analytics-qwrjnhd32t3jvyvbs9agp6.streamlit.app/](https://telecom-churn-persona-analytics-qwrjnhd32t3jvyvbs9agp6.streamlit.app/)

### Local Execution Setup
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train Model & Generate Artifacts**:
   ```bash
   python src/model_training.py
   ```

3. **Run K-Means Clustering Analysis**:
   ```bash
   python src/clustering.py
   ```

4. **Launch Streamlit Web App Locally**:
   ```bash
   streamlit run app.py
   ```
   Open browser at: `http://localhost:8501`

---

## 💡 Strategic Retention Insights

- **Month-to-Month Contracts**: Subscribers on month-to-month plans churn at >42%. Offer a 10% discount for converting to 1-year plans.
- **Fiber Optic Pricing**: High churn occurs on Fiber Optic without tech support. Bundle free Tech Support to improve retention.
- **Auto-Pay Incentive**: Electronic check payers churn at ~45%. Provide a $5 bill credit for switching to automated payments.
