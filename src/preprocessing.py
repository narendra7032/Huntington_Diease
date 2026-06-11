"""
src/preprocessing.py
Huntington Disease Prediction — Sprint 4
Preprocessing utility functions used by the app and prediction pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_data(filepath):
    """Load CSV dataset from given filepath."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def handle_missing_values(df):
    """Fill missing values: numeric → median, categorical → mode."""
    for col in df.select_dtypes(include=['int64', 'float64']).columns:
        df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include=['object']).columns:
        df[col].fillna(df[col].mode()[0], inplace=True)
    print(f"[INFO] Missing values handled.")
    return df


def remove_duplicates(df):
    """Remove duplicate rows."""
    before = df.shape[0]
    df.drop_duplicates(inplace=True)
    print(f"[INFO] Duplicates removed: {before - df.shape[0]} rows dropped.")
    return df


def encode_categoricals(df):
    """Label encode all object/categorical columns."""
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = le.fit_transform(df[col].astype(str))
    print(f"[INFO] Categorical columns encoded.")
    return df


def feature_engineering(X_train, X_test):
    """
    Create new features from existing columns.
    Applies the same transformation to both train and test.
    """
    X_train = X_train.copy()
    X_test  = X_test.copy()
    num_cols    = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    score_cols  = [c for c in num_cols if 'score' in c.lower()]
    created     = []

    if len(score_cols) >= 2:
        X_train['Total_Score_Sum'] = X_train[score_cols].sum(axis=1)
        X_test['Total_Score_Sum']  = X_test[score_cols].sum(axis=1)
        X_train['Mean_Score']      = X_train[score_cols].mean(axis=1)
        X_test['Mean_Score']       = X_test[score_cols].mean(axis=1)
        created += ['Total_Score_Sum', 'Mean_Score']

    cag_col = next((c for c in num_cols if 'cag' in c.lower()), None)
    age_col = next((c for c in num_cols if 'age' in c.lower()), None)
    if cag_col and age_col:
        X_train['CAG_Age_Ratio'] = X_train[cag_col] / (X_train[age_col] + 1)
        X_test['CAG_Age_Ratio']  = X_test[cag_col]  / (X_test[age_col]  + 1)
        created.append('CAG_Age_Ratio')

    if len(score_cols) >= 2:
        c1, c2 = score_cols[0], score_cols[1]
        fname   = f'{c1}_x_{c2}'
        X_train[fname] = X_train[c1] * X_train[c2]
        X_test[fname]  = X_test[c1]  * X_test[c2]
        created.append(fname)

    print(f"[INFO] Feature engineering done. New features: {created}")
    return X_train, X_test


def preprocess_input(input_dict, feature_list):
    """
    Preprocess a single user input dictionary for prediction.
    Reindexes to match the trained feature list.
    """
    df_in = pd.DataFrame([input_dict])
    df_in = df_in.reindex(columns=feature_list, fill_value=0)
    return df_in


def full_preprocessing_pipeline(filepath, target_col=None):
    """
    Run the full preprocessing pipeline:
    Load → Clean → Encode → Split X/y
    """
    df = load_data(filepath)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = encode_categoricals(df)

    if target_col is None:
        possible = [c for c in df.columns if any(k in c.lower()
                    for k in ['diagnosis', 'target', 'label', 'disease', 'hd'])]
        target_col = possible[0] if possible else df.columns[-1]

    X = df.drop(columns=[target_col])
    y = df[target_col]
    print(f"[INFO] Target: '{target_col}' | Features: {X.shape[1]} | Samples: {X.shape[0]}")
    return X, y, target_col
