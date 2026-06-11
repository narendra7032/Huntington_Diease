"""
src/train.py
Huntington Disease Prediction — Sprint 4
Model training script: loads data, trains final pipeline, saves model.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

# ── Import local module ────────────────────────────────────────────────────
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import full_preprocessing_pipeline, feature_engineering


def train_and_save_model(data_path, model_save_dir='models'):
    """
    Full training pipeline:
    1. Load & preprocess data
    2. Feature engineering
    3. Train-test split
    4. Train final model pipeline
    5. Evaluate
    6. Save model artifacts
    """
    print("=" * 55)
    print("  HUNTINGTON DISEASE — MODEL TRAINING SCRIPT")
    print("=" * 55)

    # ── Step 1: Preprocess ─────────────────────────────────────────────
    X, y, target_col = full_preprocessing_pipeline(data_path)

    # ── Step 2: Train-Test Split ───────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[INFO] Train: {X_train.shape} | Test: {X_test.shape}")

    # ── Step 3: Feature Engineering ───────────────────────────────────
    X_train_fe, X_test_fe = feature_engineering(X_train, X_test)
    final_features = X_train_fe.columns.tolist()

    # ── Step 4: Build & Train Final Pipeline ──────────────────────────
    final_pipeline = Pipeline(steps=[
        ('scaler', StandardScaler()),
        ('model',  RandomForestClassifier(
            n_estimators    = 100,
            max_depth       = None,
            min_samples_split = 2,
            random_state    = 42
        ))
    ])
    final_pipeline.fit(X_train_fe, y_train)
    print("[INFO] Model training complete.")

    # ── Step 5: Evaluate ──────────────────────────────────────────────
    y_pred     = final_pipeline.predict(X_test_fe)
    test_acc   = accuracy_score(y_test, y_pred)
    test_f1    = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    test_prec  = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    test_rec   = recall_score(y_test, y_pred, average='weighted', zero_division=0)

    cv         = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores  = cross_val_score(final_pipeline, X_train_fe, y_train,
                                  cv=cv, scoring='f1_weighted')

    print(f"\n[RESULTS]")
    print(f"  Test Accuracy  : {test_acc:.4f}")
    print(f"  Test F1 Score  : {test_f1:.4f}")
    print(f"  Precision      : {test_prec:.4f}")
    print(f"  Recall         : {test_rec:.4f}")
    print(f"  CV Mean F1     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Step 6: Save Artifacts ────────────────────────────────────────
    os.makedirs(model_save_dir, exist_ok=True)
    joblib.dump(final_pipeline, os.path.join(model_save_dir, 'huntington_pipeline.pkl'))
    joblib.dump(final_features, os.path.join(model_save_dir, 'final_features.pkl'))

    print(f"\n[SAVED] huntington_pipeline.pkl → {model_save_dir}/")
    print(f"[SAVED] final_features.pkl      → {model_save_dir}/")
    print("=" * 55)
    print("  TRAINING COMPLETE — Model ready for deployment!")
    print("=" * 55)

    return final_pipeline, final_features


if __name__ == '__main__':
    DATA_PATH      = 'data/1779174579398_Huntington_Disease_Dataset.csv'
    MODEL_SAVE_DIR = 'models'
    train_and_save_model(DATA_PATH, MODEL_SAVE_DIR)
