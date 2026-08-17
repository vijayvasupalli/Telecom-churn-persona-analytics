# 📊 Telecom Customer Churn & Persona Intelligence

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://telecom-churn-persona-analytics-qwrjnhd32t3jvyvbs9agp6.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit Cloud](https://img.shields.io/badge/Streamlit_Cloud-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://telecom-churn-persona-analytics-qwrjnhd32t3jvyvbs9agp6.streamlit.app/)

An end-to-end Machine Learning project to predict telecom subscriber churn and segment customers into behavioral personas using the IBM Telco Customer Churn dataset (7,043 customer accounts).

🚀 **Live Interactive Web App**: [telecom-churn-persona-analytics.streamlit.app](https://telecom-churn-persona-analytics-qwrjnhd32t3jvyvbs9agp6.streamlit.app/)

---

## 🎯 Key Highlights

- 🌐 **Live Deployed Dashboard**: Hosted on **Streamlit Cloud** with real-time customer churn prediction, risk scoring, risk factor explanations, and interactive visualizations.
- 🌲 **Supervised ML Model**: Trained a `DecisionTreeClassifier` with `max_depth=5` and class weight balancing to optimize retention metrics without overfitting.
- 🎯 **80.8% High Recall**: Successfully catches **8 out of 10 actual churners**, allowing the retention team to proactively mitigate revenue loss.
- 👥 **Unsupervised Personas**: Segmented customer accounts into 3 distinct behavioral personas using **K-Means Clustering** (validated via Elbow Method & Silhouette Scores).
- 📈 **9-Page Interactive Dashboard**: Features Data Overview, EDA, Model Evaluation, Feature Importance, Cluster Personas, Real-Time Prediction Engine, Strategic Insights, and Project Info.

---

## 📁 Repository Structure

```text
telecom-churn-project/
├── data/
│   └── telco_customer_churn.csv        # IBM Telco Churn Dataset (7,043 rows)
├── models/
│   ├── churn_model.pkl                 # DecisionTree classifier model artifact
│   └── preprocessing_pipeline.pkl      # One-Hot Encoding & Scaler pipeline
├── notebooks/
│   └── telecom_churn_analysis.ipynb    # Runnable Exploratory Jupyter notebook
├── src/
│   ├── data_preprocessing.py           # Data loading, cleaning & ColumnTransformer pipeline
│   ├── model_training.py               # Model training, depth tuning & metrics evaluation
│   ├── clustering.py                   # K-Means clustering, WCSS/Silhouette & persona summaries
│   └── prediction.py                   # Inference engine & risk factor breakdown
├── app.py                              # 9-page interactive Streamlit web dashboard
├── requirements.txt                    # Project dependencies
├── PROJECT_SUMMARY.md                  # Comprehensive testing guide & feature catalog
└── README.md                           # Main documentation
```

---

## 📊 Supervised Model Performance

| Metric | Score | Impact / Business Context |
| :--- | :---: | :--- |
| **Train Accuracy** | `73.66%` | Baseline training performance |
| **Test Accuracy** | `73.60%` | High generalization; **zero overfitting** |
| **Recall (Churn = Yes)** | **`80.75%`** | **Primary Optimization Metric**: Catches ~81% of churners |
| **Precision** | `50.17%` | Precision tradeoff to maximize churn detection |
| **F1 Score** | `61.89%` | Harmonic mean balancing recall and precision |

> 💡 **Why Recall Over Accuracy?**  
> In subscription telecom, losing an existing customer (**False Negative**) results in permanent recurring revenue loss ($500–$1,500+ LTV). Providing a retention perk (e.g., $10 bill credit) to a non-churner (**False Positive**) costs very little. Hence, the model is tuned to maximize **Recall**.

---

## 👥 Customer Personas (K-Means Clustering, $K=3$)

1. **Budget New Customers**: Short tenure (13–29 mos), low monthly charges (~$26/mo), **12.3% churn rate**.
2. **High-Value Long-Term Champions**: Long tenure (~58 mos), high monthly spend (~$89/mo), **15.4% churn rate**.
3. **High-Risk New High-Spenders**: Short tenure (~13 mos), high monthly spend (~$75/mo), **47.1% churn rate**.

---

## 🌐 Live Application & Local Setup

### Live Interactive Dashboard
👉 Access the deployed web app on Streamlit Cloud:  
**[https://telecom-churn-persona-analytics-qwrjnhd32t3jvyvbs9agp6.streamlit.app/](https://telecom-churn-persona-analytics-qwrjnhd32t3jvyvbs9agp6.streamlit.app/)**

### Local Setup & Execution

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/vijayvasupalli/Telecom-churn-persona-analytics.git
   cd Telecom-churn-persona-analytics
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train Model & Save Artifacts**:
   ```bash
   python src/model_training.py
   ```

4. **Run K-Means Persona Clustering Analysis**:
   ```bash
   python src/clustering.py
   ```

5. **Launch Streamlit App Locally**:
   ```bash
   streamlit run app.py
   ```
   Open your browser at `http://localhost:8501`.

---

## 💡 Strategic Business Retention Recommendations

- **Month-to-Month Contracts**: Subscribers on month-to-month plans churn at **>42%**. Offer a 10–15% annual discount incentive for converting to 1-year contracts.
- **Fiber Optic Support**: High churn is observed among Fiber Optic subscribers lacking Tech Support. Bundle 6 months of free Tech Support to lower churn by up to 20%.
- **Automated Payments**: Electronic check users churn at **~45%**. Offer a one-time $5 bill credit to switch to automatic Credit Card or Bank Transfer payments.

---

## 📄 License & Attribution

- **Dataset**: IBM Telco Customer Churn dataset (Kaggle).
- **Author**: Vijay Vasupalli

