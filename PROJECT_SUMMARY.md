# Features Implemented & How to Test

This document provides a beginner-friendly overview of every component built in this project, along with step-by-step testing instructions and troubleshooting tips.

---

## A. Features Implemented

| Feature / Module | Description | Implementation Location |
| :--- | :--- | :--- |
| **1. Robust Data Preprocessing & Cleaning** | Automatically loads the Telco dataset, converts blank strings in `TotalCharges` to `$0.00`, standardizes column names, drops `customerID`, and builds a Scikit-Learn `ColumnTransformer` (One-Hot Encoder + StandardScaler). | [`src/data_preprocessing.py`](file:///d:/All-Projects/AIML%20Projects/telecom-churn-project/src/data_preprocessing.py) (`prepare_data()`, `clean_data()`, `build_preprocessing_pipeline()`) |
| **2. Supervised Decision Tree Model** | Splits data (80/20 train/test stratified), fits preprocessor strictly on training data, trains `DecisionTreeClassifier` with overfitting depth controls (`max_depth=5`), and saves trained `.pkl` artifacts. | [`src/model_training.py`](file:///d:/All-Projects/AIML%20Projects/telecom-churn-project/src/model_training.py) (`train_and_evaluate_model()`) |
| **3. Model Evaluation & Metrics** | Calculates exact test metrics: Accuracy (~74.6%), Recall (~77.8%), Precision (~51.2%), F1 Score (~61.8%), and Confusion Matrix. Highlights why **Recall** is critical for customer retention. | [`src/model_training.py`](file:///d:/All-Projects/AIML%20Projects/telecom-churn-project/src/model_training.py) & [`app.py`](file:///d:/All-Projects/AIML%20Projects/telecom-churn-project/app.py) (Page 4) |
| **4. Feature Importance Ranking** | Ranks the top Gini feature importances (e.g., Contract type, Tenure, Fiber Optic, Tech Support) with the explicit caveat: *"Correlation/model reliance, not proven causation."* | [`src/model_training.py`](file:///d:/All-Projects/AIML%20Projects/telecom-churn-project/src/model_training.py) (`get_feature_names()`) |
| **5. K-Means Customer Persona Analysis** | Uses scaled numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`), computes Elbow WCSS and Silhouette scores for $K=2..6$, and assigns data-driven persona names after observing real cluster statistics. | [`src/clustering.py`](file:///d:/All-Projects/AIML%20Projects/telecom-churn-project/src/clustering.py) (`evaluate_k_selection()`, `fit_kmeans_clustering()`, `assign_persona_names()`) |
| **6. Real-Time Customer Predictor** | Takes user input, runs the saved pipeline and model, calculates churn probability %, assigns a Risk Level badge (Low/Medium/High), and outputs dynamic risk explanations. | [`src/prediction.py`](file:///d:/All-Projects/AIML%20Projects/telecom-churn-project/src/prediction.py) (`ChurnPredictor.predict_customer()`) |
| **7. Multi-Page Streamlit Web App** | 9 interactive dashboard sections: Home, Data Overview, EDA Analysis, Model Performance, Feature Importance, Personas, Predict Customer, Business Insights, and About. | [`app.py`](file:///d:/All-Projects/AIML%20Projects/telecom-churn-project/app.py) |
| **8. Jupyter Exploration Notebook** | Self-contained, runnable notebook demonstrating EDA, supervised training, and unsupervised persona clustering. | [`notebooks/telecom_churn_analysis.ipynb`](file:///d:/All-Projects/AIML%20Projects/telecom-churn-project/notebooks/telecom_churn_analysis.ipynb) |

---

## B. Step-by-Step Testing Guide

### Step 1: Install Dependencies
Open PowerShell or Command Prompt in the project folder and run:
```powershell
pip install -r requirements.txt
```

### Step 2: Verify Dataset Location
Ensure the Kaggle dataset is present at `data/telco_customer_churn.csv`.
*(The original file `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the root folder has already been copied and verified).*

### Step 3: Run Model Training & Generate Artifacts
Run the model training script to train the Decision Tree and produce model files:
```powershell
python src/model_training.py
```
**Expected Output:**
- Prints data row count (7,043 rows)
- Displays Train Accuracy vs Test Accuracy (~74.6%)
- Displays Recall (~77.8%) and Confusion Matrix
- Saves `churn_model.pkl` and `preprocessing_pipeline.pkl` into the `models/` folder.

### Step 4: Run K-Means Persona Clustering Script
Run the clustering analysis script:
```powershell
python src/clustering.py
```
**Expected Output:**
- Prints Elbow WCSS and Silhouette scores for K=2..6
- Displays the empirical Cluster Persona Summary table with customer count, average tenure, monthly charges, total charges, and churn rate per persona.

### Step 5: Launch the Streamlit Web Application
Launch the interactive web app:
```powershell
streamlit run app.py
```
**Accessing the Dashboard:**
- Streamlit will open your browser automatically at `http://localhost:8501`.

---

## C. How to Test the Prediction Form (Page 7)

Navigate to **"7. Predict Customer Churn"** in the sidebar. Test the form using these sample profiles:

### Sample Test Profile 1: High Risk Customer
- **Tenure**: `2` months
- **Contract Type**: `Month-to-month`
- **Internet Service**: `Fiber optic`
- **Tech Support**: `No`
- **Payment Method**: `Electronic check`
- **Monthly Charges**: `$85.00`
- **Total Charges**: `$170.00`

👉 **Expected Output**:
- **Prediction**: `Yes (Likely to Churn)`
- **Churn Probability**: `~75% - 85%`
- **Risk Badge**: `High Risk` (Red badge)
- **Explanation**: Highlights month-to-month contract, short tenure, fiber optic high charge, no tech support, and electronic check payment.

---

### Sample Test Profile 2: Low Risk Customer
- **Tenure**: `60` months
- **Contract Type**: `Two year`
- **Internet Service**: `DSL`
- **Tech Support**: `Yes`
- **Payment Method**: `Credit card (automatic)`
- **Monthly Charges**: `$45.00`
- **Total Charges**: `$2,700.00`

👉 **Expected Output**:
- **Prediction**: `No (Likely to Stay)`
- **Churn Probability**: `< 15%`
- **Risk Badge**: `Low Risk` (Green badge)
- **Explanation**: Highlights long-term contract stability and automatic recurring payment.

---

## D. Common Troubleshooting Issues & Solutions

1. **`FileNotFoundError: Dataset file not found at 'data/telco_customer_churn.csv'`**
   - **Solution**: Ensure `telco_customer_churn.csv` is copied inside the `data/` directory.

2. **`ModuleNotFoundError: No module named 'sklearn'` or `'streamlit'`**
   - **Solution**: Run `python -m pip install -r requirements.txt` to install dependencies into your active Python environment.

3. **`FileNotFoundError: Model or Pipeline artifacts not found at 'models/...'`**
   - **Solution**: Run `python src/model_training.py` once to generate the `.pkl` files in the `models/` directory.

4. **Port 8501 in Use Error when running Streamlit**
   - **Solution**: Run `streamlit run app.py --server.port 8502` to use an alternate port.
