# Decision Tree training and model evaluation script

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from data_preprocessing import prepare_data, build_preprocessing_pipeline


def get_feature_names(preprocessor, X):
    # Retrieve clean feature names after one-hot encoding
    feature_names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            feature_names.extend(cols)
        elif name == "cat":
            if hasattr(trans, "named_steps") and "onehot" in trans.named_steps:
                try:
                    cat_cols = trans.named_steps["onehot"].get_feature_names_out(cols)
                    feature_names.extend(cat_cols)
                except AttributeError:
                    feature_names.extend(cols)
            else:
                feature_names.extend(cols)
        elif name == "remainder" and trans == "passthrough":
            feature_names.extend([X.columns[i] for i in cols if i < len(X.columns)])

    return feature_names


def train_and_evaluate_model(
    data_path="data/telco_customer_churn.csv",
    models_dir="models",
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
):
    print("Training Decision Tree Churn Model...")

    # Load cleaned features and target
    df_clean, X, y = prepare_data(data_path)

    # 80/20 train/test split with stratification so churn ratio stays equal
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    # Fit preprocessor only on X_train to avoid data leakage
    preprocessor = build_preprocessing_pipeline(X_train)
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    # Decision tree classifier
    # max_depth=5 prevents deep tree memorization (overfitting)
    # class_weight='balanced' ensures minority churn class gets equal weight
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state
    )
    model.fit(X_train_trans, y_train)

    # Evaluate predictions
    y_train_pred = model.predict(X_train_trans)
    y_test_pred = model.predict(X_test_trans)
    y_test_proba = model.predict_proba(X_test_trans)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_prec = precision_score(y_test, y_test_pred)
    test_rec = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)
    cm = confusion_matrix(y_test, y_test_pred)
    clf_report = classification_report(y_test, y_test_pred, target_names=["Non-Churn", "Churn"])

    metrics = {
        "train_accuracy": float(train_acc),
        "test_accuracy": float(test_acc),
        "precision": float(test_prec),
        "recall": float(test_rec),
        "f1_score": float(test_f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": clf_report
    }

    print(f"\nTrain Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"Test Precision: {test_prec:.4f}")
    print(f"Test Recall   : {test_rec:.4f} (Focus metric: catches actual churners)")
    print(f"Test F1 Score : {test_f1:.4f}")

    # Feature importance extraction
    # Note: Shows features model relied on for split decisions, not proven causality
    feature_names = get_feature_names(preprocessor, X_train)
    importances = model.feature_importances_
    
    if len(feature_names) != len(importances):
        feature_names = [f"Feature_{i}" for i in range(len(importances))]

    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    print("\nTop 10 Feature Importances:")
    print(fi_df.head(10).to_string(index=False))

    # Save trained model and pipeline
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "churn_model.pkl")
    pipeline_path = os.path.join(models_dir, "preprocessing_pipeline.pkl")

    joblib.dump(model, model_path)
    joblib.dump(preprocessor, pipeline_path)
    print(f"\nSaved artifacts to {models_dir}/")

    return {
        "model": model,
        "preprocessor": preprocessor,
        "metrics": metrics,
        "feature_importances": fi_df,
        "test_data": (X_test, y_test, y_test_pred, y_test_proba)
    }


if __name__ == "__main__":
    results = train_and_evaluate_model()
