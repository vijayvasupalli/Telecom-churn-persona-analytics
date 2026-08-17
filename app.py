"""
Telecom Customer Churn Prediction & Behavioral Persona Analysis Dashboard
Streamlit Application (app.py)
"""

import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

# Ensure src/ module directory is in path
sys.path.append(os.path.abspath("src"))

from data_preprocessing import prepare_data, clean_data, load_raw_data
from model_training import train_and_evaluate_model
from clustering import evaluate_k_selection, fit_kmeans_clustering
from prediction import ChurnPredictor


# Set Page Configuration
st.set_page_config(
    page_title="Telecom Churn & Persona Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply Custom CSS Styling for a Premium UI Experience
st.markdown("""
<style>
    /* Metric Cards */
    .metric-card {
        background-color: #1e293b;
        border-radius: 10px;
        padding: 18px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        text-align: center;
        border-left: 5px solid #3b82f6;
        color: #f8fafc;
    }
    .metric-title {
        font-size: 0.9rem;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #38bdf8;
    }
    
    /* Section Headers */
    .section-header {
        font-size: 1.6rem;
        font-weight: 700;
        color: #1e293b;
        margin-top: 10px;
        margin-bottom: 15px;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 5px;
    }
    
    /* Risk Badges */
    .badge-low {
        background-color: #10b981;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .badge-medium {
        background-color: #f59e0b;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .badge-high {
        background-color: #ef4444;
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_dataset_cached():
    """Loads and cleans dataset once per session."""
    return prepare_data("data/telco_customer_churn.csv")


def ensure_models_exist():
    """Trains and saves models if missing."""
    if not os.path.exists("models/churn_model.pkl") or not os.path.exists("models/preprocessing_pipeline.pkl"):
        st.info("Training initial machine learning model... Please wait a few seconds.")
        train_and_evaluate_model()


def main():
    st.sidebar.title("📡 Churn & Persona AI")
    st.sidebar.caption("Telecom Intelligence Dashboard")
    
    navigation_options = [
        "1. Home Overview",
        "2. Data Overview",
        "3. Churn EDA Analysis",
        "4. ML Model Performance",
        "5. Feature Importance",
        "6. Customer Personas (K-Means)",
        "7. Predict Customer Churn",
        "8. Business Insights",
        "9. About Project"
    ]
    
    choice = st.sidebar.radio("Navigate Pages", navigation_options)
    
    # Load dataset
    try:
        df_clean, X, y = load_dataset_cached()
    except Exception as e:
        st.error(f"Error loading dataset from 'data/telco_customer_churn.csv': {str(e)}")
        st.info("Please verify the file exists in 'data/telco_customer_churn.csv'.")
        return

    ensure_models_exist()

    # ---------------------------------------------------------
    # 1. HOME OVERVIEW
    # ---------------------------------------------------------
    if choice == "1. Home Overview":
        st.title("📡 Telecom Customer Churn & Persona Analysis")
        st.markdown("""
        Welcome to the **Telecom Customer Churn Prediction and Behavioral Persona Analysis** platform.
        This machine learning solution provides automated insights into customer attrition drivers,
        groups customers into actionable behavioral personas using **K-Means Clustering**, and predicts individual customer churn using a **Decision Tree Classifier**.
        """)
        
        st.subheader("Key Dataset Metrics")
        m1, m2, m3, m4 = st.columns(4)
        
        total_customers = len(df_clean)
        churned_customers = int((df_clean["Churn"] == 1).sum())
        churn_rate = (churned_customers / total_customers) * 100
        avg_tenure = df_clean["tenure"].mean()
        avg_monthly = df_clean["MonthlyCharges"].mean()
        
        m1.markdown(f'<div class="metric-card"><div class="metric-title">Total Customers</div><div class="metric-value">{total_customers:,}</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-card"><div class="metric-title">Overall Churn Rate</div><div class="metric-value">{churn_rate:.1f}%</div></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="metric-card"><div class="metric-title">Avg Tenure</div><div class="metric-value">{avg_tenure:.1f} Mo</div></div>', unsafe_allow_html=True)
        m4.markdown(f'<div class="metric-card"><div class="metric-title">Avg Monthly Charge</div><div class="metric-value">${avg_monthly:.2f}</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🎯 Primary Objectives")
            st.markdown("""
            - **Identify High-Risk Customers**: Predict churn before it occurs using a supervised Decision Tree.
            - **Understand Churn Drivers**: Pinpoint critical features (e.g. Contract type, Tech Support, Internet Service).
            - **Segment Customer Base**: Group subscribers into personas using unsupervised K-Means clustering.
            - **Deliver Business Action**: Recommend targeted retention strategies based on empirical data patterns.
            """)
        with col2:
            st.subheader("💡 Why Focus on Churn?")
            st.info("""
            Acquiring a new telecom customer costs **5x to 25x more** than retaining an existing one.
            By proactively identifying customers showing churn risk indicators (e.g., short tenure on month-to-month contracts),
            retention teams can offer personalized incentives to preserve recurring monthly revenue.
            """)

    # ---------------------------------------------------------
    # 2. DATA OVERVIEW
    # ---------------------------------------------------------
    elif choice == "2. Data Overview":
        st.title("📋 Data Overview & Cleaning Summary")
        st.write("Examine the structure, column types, missing value audit, and cleaned dataset.")

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Total Rows", f"{len(df_clean):,}")
            st.metric("Total Columns", f"{len(df_clean.columns)}")
        with c2:
            st.metric("Categorical Features", f"{len(X.select_dtypes(include=['object']).columns)}")
            st.metric("Numerical Features", f"{len(X.select_dtypes(include=[np.number]).columns)}")

        st.subheader("Data Cleaning Log")
        st.success("""
        - **TotalCharges Coercion**: Converted `TotalCharges` from string to numeric. 11 blank entries (tenure = 0) were imputed with `$0.00`.
        - **Target Standardization**: Mapped `Churn` column string values ('Yes'/'No') to binary integers (`1`/`0`).
        - **Feature Exclusion**: Excluded `customerID` from ML modeling to avoid model overfitting on arbitrary IDs.
        - **Duplicate Rows**: Verified 0 duplicate records.
        """)

        st.subheader("Dataset Preview")
        search_query = st.text_input("Filter table by text search:", "")
        if search_query:
            filtered_df = df_clean[df_clean.astype(str).apply(lambda row: row.str.contains(search_query, case=False).any(), axis=1)]
            st.dataframe(filtered_df.head(50), use_container_width=True)
        else:
            st.dataframe(df_clean.head(50), use_container_width=True)

        st.subheader("Column Summary Statistics")
        st.dataframe(df_clean.describe(include="all").T, use_container_width=True)

    # ---------------------------------------------------------
    # 3. CHURN EDA ANALYSIS
    # ---------------------------------------------------------
    elif choice == "3. Churn EDA Analysis":
        st.title("📈 Exploratory Data Analysis (EDA)")
        st.write("Visualizing relationships between telecom services, subscriber demographics, and customer churn.")

        df_plot = df_clean.copy()
        df_plot["Churn_Label"] = df_plot["Churn"].map({1: "Churned (Yes)", 0: "Retained (No)"})

        # Chart 1: Churn Distribution
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Overall Churn Distribution")
            fig1 = px.pie(
                df_plot, names="Churn_Label", title="Customer Churn Percentage",
                color="Churn_Label", color_discrete_map={"Churned (Yes)": "#ef4444", "Retained (No)": "#3b82f6"},
                hole=0.4
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            st.subheader("Churn vs Contract Type")
            fig2 = px.histogram(
                df_plot, x="Contract", color="Churn_Label", barmode="group",
                title="Churn Count by Contract Type",
                color_discrete_map={"Churned (Yes)": "#ef4444", "Retained (No)": "#3b82f6"}
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("---")

        # Chart 2: Tenure & Monthly Charges
        col3, col4 = st.columns(2)
        with col3:
            st.subheader("Churn vs Customer Tenure (Months)")
            fig3 = px.box(
                df_plot, x="Churn_Label", y="tenure", color="Churn_Label",
                title="Tenure Distribution by Churn Status",
                color_discrete_map={"Churned (Yes)": "#ef4444", "Retained (No)": "#3b82f6"}
            )
            st.plotly_chart(fig3, use_container_width=True)

        with col4:
            st.subheader("Churn vs Monthly Charges ($)")
            fig4 = px.histogram(
                df_plot, x="MonthlyCharges", color="Churn_Label", nbins=30,
                title="Monthly Charges Distribution by Churn Status",
                color_discrete_map={"Churned (Yes)": "#ef4444", "Retained (No)": "#3b82f6"}
            )
            st.plotly_chart(fig4, use_container_width=True)

        st.markdown("---")

        # Chart 3: Services
        col5, col6 = st.columns(2)
        with col5:
            st.subheader("Churn vs Internet Service")
            fig5 = px.histogram(
                df_plot, x="InternetService", color="Churn_Label", barmode="group",
                title="Churn by Internet Service Type",
                color_discrete_map={"Churned (Yes)": "#ef4444", "Retained (No)": "#3b82f6"}
            )
            st.plotly_chart(fig5, use_container_width=True)

        with col6:
            st.subheader("Churn vs Tech Support")
            fig6 = px.histogram(
                df_plot, x="TechSupport", color="Churn_Label", barmode="group",
                title="Churn by Tech Support Status",
                color_discrete_map={"Churned (Yes)": "#ef4444", "Retained (No)": "#3b82f6"}
            )
            st.plotly_chart(fig6, use_container_width=True)

    # ---------------------------------------------------------
    # 4. ML MODEL PERFORMANCE
    # ---------------------------------------------------------
    elif choice == "4. ML Model Performance":
        st.title("🤖 Supervised Decision Tree Model Evaluation")
        st.write("Evaluating the trained `DecisionTreeClassifier` on the unseen 20% test dataset.")

        results = train_and_evaluate_model()
        metrics = results["metrics"]

        # Metrics display
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Train Accuracy", f"{metrics['train_accuracy']*100:.2f}%")
        col2.metric("Test Accuracy", f"{metrics['test_accuracy']*100:.2f}%")
        col3.metric("Precision", f"{metrics['precision']*100:.2f}%")
        col4.metric("Recall", f"{metrics['recall']*100:.2f}%")
        col5.metric("F1 Score", f"{metrics['f1_score']*100:.2f}%")

        st.markdown("---")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Confusion Matrix")
            cm = np.array(metrics["confusion_matrix"])
            fig_cm = px.imshow(
                cm, text_auto=True,
                x=["Predicted Retained", "Predicted Churned"],
                y=["Actual Retained", "Actual Churned"],
                color_continuous_scale="Blues",
                title="Test Set Confusion Matrix"
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with c2:
            st.subheader("Understanding Confusion Matrix Terms")
            st.markdown(f"""
            - **True Negative (TN = {cm[0][0]})**: Correctly identified retained customers.
            - **False Positive (FP = {cm[0][1]})**: Retained customers falsely flagged as churners (minor retention cost).
            - **False Negative (FN = {cm[1][0]})**: Churners missed by the model (high business risk!).
            - **True Positive (TP = {cm[1][1]})**: Correctly identified churners caught in time.
            """)
            st.warning("""
            **Why Recall Matters Most in Telecom Churn:**
            Missing an actual churner (False Negative) results in permanent customer loss and lost lifetime subscription value.
            Therefore, we prioritize **Recall** to capture as many true churners as possible.
            """)

        st.subheader("Classification Report")
        st.code(metrics["classification_report"], language="text")

    # ---------------------------------------------------------
    # 5. FEATURE IMPORTANCE
    # ---------------------------------------------------------
    elif choice == "5. Feature Importance":
        st.title("🎯 Feature Importance Analysis")
        st.write("Discovering which customer attributes the Decision Tree relied upon most heavily for its decisions.")

        results = train_and_evaluate_model()
        fi_df = results["feature_importances"]

        top_n = st.slider("Select Top N Features to Display:", 5, 20, 10)
        fi_top = fi_df.head(top_n).sort_values(by="Importance", ascending=True)

        fig_fi = px.bar(
            fi_top, x="Importance", y="Feature", orientation="h",
            title=f"Top {top_n} Features Ranked by Gini Importance",
            color="Importance", color_continuous_scale="Viridis"
        )
        st.plotly_chart(fig_fi, use_container_width=True)

        st.info("""
        ⚠️ **Important Causal Caveat**:
        Feature importance reflects which features split the Decision Tree nodes most effectively.
        **It shows correlation and model reliance — it does not prove direct physical causation.**
        For example, while `Contract_Two year` has high importance, forcing a customer onto a two-year contract without good service may not automatically lower churn if the service quality is poor.
        """)

    # ---------------------------------------------------------
    # 6. CUSTOMER PERSONAS (K-MEANS)
    # ---------------------------------------------------------
    elif choice == "6. Customer Personas (K-Means)":
        st.title("👥 Unsupervised Customer Behavioral Personas")
        st.write("Using **K-Means Clustering** on numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`) to discover natural customer personas.")

        st.subheader("1. Scientific Determination of K (Elbow Method & Silhouette Score)")
        eval_df, _, _ = evaluate_k_selection(df_clean)

        col1, col2 = st.columns(2)
        with col1:
            fig_elbow = px.line(eval_df, x="K", y="Inertia_WCSS", markers=True, title="Elbow Method (WCSS vs K)")
            st.plotly_chart(fig_elbow, use_container_width=True)
        with col2:
            fig_sil = px.line(eval_df, x="K", y="Silhouette_Score", markers=True, title="Silhouette Score vs K", color_discrete_sequence=["#10b981"])
            st.plotly_chart(fig_sil, use_container_width=True)

        st.markdown("---")

        st.subheader("2. Empirical Persona Clusters (K=3)")
        k_choice = st.slider("Select Number of Clusters (K):", 2, 5, 3)
        cluster_results = fit_kmeans_clustering(df_clean, n_clusters=k_choice)
        summary_df = cluster_results["summary_table"]
        df_clustered = cluster_results["clustered_data"]

        st.dataframe(summary_df, use_container_width=True)

        st.subheader("3. Cluster Persona Visualizations")
        fig_scatter = px.scatter(
            df_clustered, x="tenure", y="MonthlyCharges", color="Persona_Name",
            size="TotalCharges", hover_data=["Contract", "InternetService", "Churn"],
            title=f"Customer Personas (Tenure vs Monthly Charges) [K={k_choice}]",
            opacity=0.7
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            fig_size = px.bar(summary_df, x="Persona_Name", y="Customer_Count", color="Persona_Name", title="Customer Count per Persona")
            st.plotly_chart(fig_size, use_container_width=True)
        with col4:
            fig_churn_pct = px.bar(summary_df, x="Persona_Name", y="Churn_Rate_Pct", color="Persona_Name", title="Churn Rate % per Persona")
            st.plotly_chart(fig_churn_pct, use_container_width=True)

    # ---------------------------------------------------------
    # 7. PREDICT CUSTOMER CHURN
    # ---------------------------------------------------------
    elif choice == "7. Predict Customer Churn":
        st.title("🔮 Interactive Customer Churn Predictor")
        st.write("Enter subscriber details below to run the trained model and predict churn risk.")

        predictor = ChurnPredictor()

        with st.form("churn_prediction_form"):
            st.subheader("Customer Demographics & Account Info")
            col1, col2, col3 = st.columns(3)
            with col1:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                partner = st.selectbox("Has Partner?", ["No", "Yes"])
                dependents = st.selectbox("Has Dependents?", ["No", "Yes"])
                tenure = st.slider("Tenure (Months)", 0, 72, 12)

            with col2:
                phone = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])

            with col3:
                device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
                tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
                streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

            st.subheader("Contract & Billing Options")
            col4, col5, col6 = st.columns(3)
            with col4:
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Paperless Billing?", ["Yes", "No"])
            with col5:
                payment_method = st.selectbox("Payment Method", [
                    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
                ])
            with col6:
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=1.0)
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=9000.0, value=float(tenure * monthly_charges), step=10.0)

            submit_btn = st.form_submit_button("🚀 Run Churn Prediction")

        if submit_btn:
            customer_dict = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple_lines,
                "InternetService": internet,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges
            }

            res = predictor.predict_customer(customer_dict)

            if "error" in res:
                st.error(res["message"])
            else:
                st.markdown("---")
                st.subheader("Prediction Output")
                
                c1, c2, c3 = st.columns(3)
                c1.metric("Predicted Output", res["prediction"])
                c2.metric("Churn Probability", f"{res['churn_probability']:.1f}%")
                
                risk_lvl = res["risk_level"]
                if "High" in risk_lvl:
                    c3.markdown(f'Risk Level: <span class="badge-high">{risk_lvl}</span>', unsafe_allow_html=True)
                elif "Medium" in risk_lvl:
                    c3.markdown(f'Risk Level: <span class="badge-medium">{risk_lvl}</span>', unsafe_allow_html=True)
                else:
                    c3.markdown(f'Risk Level: <span class="badge-low">{risk_lvl}</span>', unsafe_allow_html=True)

                st.subheader("Key Risk Drivers & Explanation Points")
                for pt in res["explanation_points"]:
                    st.write(f"• {pt}")

    # ---------------------------------------------------------
    # 8. BUSINESS INSIGHTS
    # ---------------------------------------------------------
    elif choice == "8. Business Insights":
        st.title("💡 Strategic Business Insights & Recommendations")
        st.write("Pattern-based retention strategies derived from empirical data analysis.")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("1. Month-to-Month Contract Risk")
            st.warning("""
            **Observation**: Customers on Month-to-month contracts exhibit churn rates exceeding **42%**, compared to < 11% for 1-year and < 3% for 2-year contracts.
            
            **Actionable Strategy**:
            - Launch a "Contract Upgrade Discount" offering a 10% monthly discount if month-to-month users commit to a 12-month contract.
            """)

            st.subheader("2. Fiber Optic High Price Sensitivity")
            st.warning("""
            **Observation**: Fiber Optic subscribers churn at a significantly higher rate than DSL subscribers, driven by higher bill amounts ($70–$110/mo) without adequate support.
            
            **Actionable Strategy**:
            - Bundle free Tech Support or Device Protection for Fiber Optic plans to increase perceived value and customer stickiness.
            """)

        with col2:
            st.subheader("3. Grace Window Onboarding (Tenure < 12 Months)")
            st.warning("""
            **Observation**: The highest volume of customer departures occurs within the first 6–12 months of service.
            
            **Actionable Strategy**:
            - Implement a 90-day proactive customer satisfaction check-in call and onboarding email sequence for new subscribers.
            """)

            st.subheader("4. Payment Method Automation")
            st.warning("""
            **Observation**: Electronic check payers have a churn rate of ~45%, whereas automatic Credit Card / Bank Transfer payers churn at ~16%.
            
            **Actionable Strategy**:
            - Offer a $5 one-time bill credit for switching from manual Electronic Checks to automatic recurring payments.
            """)

    # ---------------------------------------------------------
    # 9. ABOUT PROJECT
    # ---------------------------------------------------------
    elif choice == "9. About Project":
        st.title("ℹ️ About This Project")
        st.markdown("""
        ### Telecom Customer Churn Prediction and Behavioral Persona Analysis
        **Author**: Expert ML Engineer & Python Developer  
        **Dataset**: Kaggle IBM Telco Customer Churn Dataset (7,043 customer records)  
        **Tech Stack**: Python, Pandas, Scikit-Learn, Streamlit, Plotly, Joblib  

        #### Project Architecture
        - `src/data_preprocessing.py`: Robust data cleaning, coercion, missing value handling, and Scikit-Learn `ColumnTransformer` preprocessing pipeline.
        - `src/model_training.py`: Stratified train/test splitting, decision tree classifier training with class balancing and max depth limits, and model evaluation metrics.
        - `src/clustering.py`: Unsupervised K-Means clustering, Elbow method & Silhouette score evaluation, and empirical persona assignment.
        - `src/prediction.py`: Pipeline loading and individual customer churn prediction with risk scoring and explanations.
        - `app.py`: Interactive Streamlit dashboard.
        """)


if __name__ == "__main__":
    main()
