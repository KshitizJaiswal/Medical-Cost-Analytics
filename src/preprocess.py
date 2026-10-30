"""
Data preprocessing pipeline for Medical Insurance Cost Prediction.
Fetches data from MongoDB, checks quality, encodes categorical features,
creates classification target, performs train-test split, and scales features
without data leakage.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE, TEST_SIZE
from src.db_utils import fetch_dataframe, get_db


def check_and_clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Check for missing values and duplicates. Drop duplicate rows.
    
    Returns cleaned DataFrame and quality report dict.
    """
    initial_rows = len(df)
    missing_counts = df.isnull().sum().to_dict()
    has_missing = any(count > 0 for count in missing_counts.values())

    # Detect and drop duplicates
    duplicate_mask = df.duplicated()
    duplicate_count = int(duplicate_mask.sum())
    df_clean = df.drop_duplicates().reset_index(drop=True)
    cleaned_rows = len(df_clean)

    report = {
        "initial_rows": initial_rows,
        "cleaned_rows": cleaned_rows,
        "duplicates_removed": duplicate_count,
        "missing_counts": missing_counts,
        "has_missing": has_missing,
    }
    return df_clean, report


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features:
    - sex: male=1, female=0
    - smoker: yes=1, no=0
    - region: one-hot encoded with pd.get_dummies(drop_first=True)
    """
    df_encoded = df.copy()

    # Binary mappings
    df_encoded["sex"] = df_encoded["sex"].map({"male": 1, "female": 0}).astype(int)
    df_encoded["smoker"] = df_encoded["smoker"].map({"yes": 1, "no": 0}).astype(int)

    # One-hot encode region, dropping first category as baseline
    df_encoded = pd.get_dummies(
        df_encoded, columns=["region"], drop_first=True, dtype=int
    )

    return df_encoded


def prepare_data(
    df: Optional[pd.DataFrame] = None,
    db: Any = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """
    End-to-end data preparation following strict anti-leakage rules:
    1. Fetch DataFrame from MongoDB (unless pre-supplied).
    2. Check missing values and drop duplicate rows.
    3. Compute charges median and create binary classification label 'high_cost'.
    4. Encode features (sex, smoker, region).
    5. Define feature matrix X without 'charges' or 'high_cost'.
    6. Perform train-test split:
       - Plain split for regression.
       - Stratified split for classification.
    7. Fit StandardScaler on training features only; transform train and test.
    
    Returns dictionary with all datasets, targets, scaler, and metadata.
    """
    # 1. Fetch from MongoDB if not provided
    if df is None:
        database = db if db is not None else get_db()
        raw_df = fetch_dataframe(db=database)
    else:
        raw_df = df.copy()

    if raw_df.empty:
        raise ValueError("The policyholders collection is empty. Load the CSV first.")

    # 2. Quality check & drop duplicates
    df_clean, quality_report = check_and_clean_data(raw_df)

    # 3. Create classification target using full clean dataset median
    median_charges = float(df_clean["charges"].median())
    df_clean["high_cost"] = (df_clean["charges"] > median_charges).astype(int)

    # 4. Encode features
    df_encoded = encode_features(df_clean)

    # 5. Define feature matrix X and targets
    feature_cols = [
        col for col in df_encoded.columns if col not in ("charges", "high_cost")
    ]
    X = df_encoded[feature_cols].copy()
    y_reg = df_encoded["charges"].copy()
    y_clf = df_encoded["high_cost"].copy()

    # Verify no data leakage
    assert "charges" not in X.columns, "Leakage detected: 'charges' found in X"
    assert "high_cost" not in X.columns, "Leakage detected: 'high_cost' found in X"

    # 6. Train-test split
    # Plain split for regression
    X_train_reg_df, X_test_reg_df, y_reg_train, y_reg_test = train_test_split(
        X, y_reg, test_size=test_size, random_state=random_state
    )

    # Stratified split for classification
    X_train_clf_df, X_test_clf_df, y_clf_train, y_clf_test = train_test_split(
        X, y_clf, test_size=test_size, random_state=random_state, stratify=y_clf
    )

    # 7. Scale continuous features: age, bmi, children (fit on train only!)
    numeric_cols = ["age", "bmi", "children"]

    # Scaler for regression split
    scaler_reg = StandardScaler()
    scaler_reg.fit(X_train_reg_df[numeric_cols])

    X_train_reg = X_train_reg_df.copy()
    X_test_reg = X_test_reg_df.copy()
    X_train_reg[numeric_cols] = scaler_reg.transform(X_train_reg_df[numeric_cols])
    X_test_reg[numeric_cols] = scaler_reg.transform(X_test_reg_df[numeric_cols])

    # Scaler for classification split
    scaler_clf = StandardScaler()
    scaler_clf.fit(X_train_clf_df[numeric_cols])

    X_train_clf = X_train_clf_df.copy()
    X_test_clf = X_test_clf_df.copy()
    X_train_clf[numeric_cols] = scaler_clf.transform(X_train_clf_df[numeric_cols])
    X_test_clf[numeric_cols] = scaler_clf.transform(X_test_clf_df[numeric_cols])

    return {
        # Primary default matrices (stratified split standard)
        "X_train": X_train_clf,
        "X_test": X_test_clf,
        # Regression specific
        "X_train_reg": X_train_reg,
        "X_test_reg": X_test_reg,
        "y_reg_train": y_reg_train,
        "y_reg_test": y_reg_test,
        # Classification specific
        "X_train_clf": X_train_clf,
        "X_test_clf": X_test_clf,
        "y_clf_train": y_clf_train,
        "y_clf_test": y_clf_test,
        # Metadata and artifacts
        "feature_names": feature_cols,
        "scaler": scaler_reg,
        "scaler_clf": scaler_clf,
        "median_charges": median_charges,
        "df_clean": df_clean,
        "df_encoded": df_encoded,
        "quality_report": quality_report,
    }

