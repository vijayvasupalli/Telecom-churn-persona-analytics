# Customer persona segmentation using K-Means Clustering

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from data_preprocessing import prepare_data


def evaluate_k_selection(df_clean, feature_cols=None, k_range=range(2, 7), random_state=42):
    # Test K range to pick cluster size using WCSS (Inertia) and Silhouette score
    if feature_cols is None:
        feature_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

    X_cluster = df_clean[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    inertias = []
    silhouette_scores = []
    k_values = list(k_range)

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, labels))

    evaluation_df = pd.DataFrame({
        "K": k_values,
        "Inertia_WCSS": inertias,
        "Silhouette_Score": silhouette_scores
    })

    return evaluation_df, X_scaled, scaler


def assign_persona_names(summary_df):
    # Name clusters dynamically based on empirical averages
    personas = {}
    med_tenure = summary_df["Avg_Tenure_Months"].median()
    med_monthly = summary_df["Avg_Monthly_Charges"].median()
    med_churn = summary_df["Churn_Rate_Pct"].median()

    for _, row in summary_df.iterrows():
        k = int(row["Cluster"])
        tenure = row["Avg_Tenure_Months"]
        monthly = row["Avg_Monthly_Charges"]
        churn = row["Churn_Rate_Pct"]

        if tenure > med_tenure and monthly < med_monthly:
            name = "Long-Term Low-Spend Loyalists"
        elif tenure > med_tenure and monthly >= med_monthly:
            name = "High-Value Long-Term Champions"
        elif tenure <= med_tenure and churn >= med_churn and monthly >= med_monthly:
            name = "High-Risk New High-Spenders"
        elif tenure <= med_tenure and monthly < med_monthly:
            name = "Budget New Customers"
        else:
            name = f"Cluster {k} - Moderate Users"

        personas[k] = name

    return personas


def fit_kmeans_clustering(df_clean, n_clusters=3, feature_cols=None, random_state=42):
    # Fit K-Means on numeric features
    if feature_cols is None:
        feature_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

    X_cluster = df_clean[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    df_clustered = df_clean.copy()
    df_clustered["Cluster"] = cluster_labels

    # Calculate cluster statistics
    summary_rows = []
    total_cust = len(df_clustered)

    for k in range(n_clusters):
        c_df = df_clustered[df_clustered["Cluster"] == k]
        c_count = len(c_df)
        c_pct = (c_count / total_cust) * 100
        churn_rate = (c_df["Churn"] == 1).mean() * 100 if "Churn" in c_df.columns else 0.0

        summary_rows.append({
            "Cluster": k,
            "Customer_Count": c_count,
            "Percentage": round(c_pct, 1),
            "Avg_Tenure_Months": round(c_df["tenure"].mean(), 1),
            "Avg_Monthly_Charges": round(c_df["MonthlyCharges"].mean(), 2),
            "Avg_Total_Charges": round(c_df["TotalCharges"].mean(), 2),
            "Churn_Rate_Pct": round(churn_rate, 1)
        })

    summary_df = pd.DataFrame(summary_rows)
    personas = assign_persona_names(summary_df)
    summary_df["Persona_Name"] = summary_df["Cluster"].map(personas)
    df_clustered["Persona_Name"] = df_clustered["Cluster"].map(personas)

    return {
        "kmeans_model": kmeans,
        "scaler": scaler,
        "summary_table": summary_df,
        "clustered_data": df_clustered,
        "personas": personas
    }


if __name__ == "__main__":
    df_clean, X, y = prepare_data()
    eval_df, _, _ = evaluate_k_selection(df_clean)
    print("Elbow & Silhouette Evaluation:")
    print(eval_df.to_string(index=False))

    results = fit_kmeans_clustering(df_clean, n_clusters=3)
    print("\nCustomer Personas:")
    print(results["summary_table"].to_string(index=False))
