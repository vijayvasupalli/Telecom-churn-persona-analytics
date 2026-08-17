# Data cleaning and pipeline setup script

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


def load_raw_data(file_path="data/telco_customer_churn.csv"):
    # Load dataset and clean column name whitespace
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing CSV file at {file_path}")
    
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()
    return df


def clean_data(df):
    # Make a working copy
    data = df.copy()

    # Normalize Churn column name if needed
    for c in data.columns:
        if c.lower() == "churn" and c != "Churn":
            data.rename(columns={c: "Churn"}, inplace=True)
            break

    # Fix TotalCharges - blank spaces happen when tenure is 0, so convert to 0.0
    tot_col = None
    for c in data.columns:
        if c.lower() in ["totalcharges", "total_charges"]:
            tot_col = c
            break

    if tot_col:
        data[tot_col] = pd.to_numeric(data[tot_col], errors="coerce").fillna(0.0)
        if tot_col != "TotalCharges":
            data.rename(columns={tot_col: "TotalCharges"}, inplace=True)

    # Standardize common column names
    for c in data.columns:
        if c.lower() == "tenure":
            data.rename(columns={c: "tenure"}, inplace=True)
        elif c.lower() in ["monthlycharges", "monthly_charges"]:
            data.rename(columns={c: "MonthlyCharges"}, inplace=True)

    # Map target: Yes -> 1, No -> 0
    if "Churn" in data.columns:
        if not pd.api.types.is_numeric_dtype(data["Churn"]):
            data["Churn"] = data["Churn"].astype(str).str.strip().map({"Yes": 1, "No": 0}).astype(int)

    # Remove any duplicate rows
    data.drop_duplicates(inplace=True)
    return data


def get_feature_target_split(df):
    # Drop customerID so model doesn't memorize random customer IDs
    drop_cols = [c for c in df.columns if c.lower() in ["customerid", "customer_id", "id"]]
    if "Churn" in df.columns:
        drop_cols.append("Churn")

    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df["Churn"] if "Churn" in df.columns else None

    return X, y


def build_preprocessing_pipeline(X):
    # Split features into numeric and categorical
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    num_pipe = Pipeline([("scaler", StandardScaler())])
    cat_pipe = Pipeline([("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))])

    # Combined preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols)
        ],
        remainder="passthrough"
    )

    return preprocessor


def prepare_data(file_path="data/telco_customer_churn.csv"):
    df_raw = load_raw_data(file_path)
    df_clean = clean_data(df_raw)
    X, y = get_feature_target_split(df_clean)
    return df_clean, X, y


if __name__ == "__main__":
    df_clean, X, y = prepare_data()
    print(f"Data ready. Shape: {df_clean.shape}, Features: {X.shape[1]}")
