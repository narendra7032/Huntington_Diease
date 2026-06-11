"""
src/predict.py
Huntington Disease Prediction — Sprint 4
Prediction utility: load model and predict for single or batch inputs.
"""

import os
import csv
import joblib
import datetime
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


def load_pipeline(model_dir='models'):
    """Load the saved pipeline and feature list from disk."""
    pipeline_path  = os.path.join(model_dir, 'huntington_pipeline.pkl')
    features_path  = os.path.join(model_dir, 'final_features.pkl')

    if not os.path.exists(pipeline_path):
        raise FileNotFoundError(f"[ERROR] Pipeline not found at: {pipeline_path}")
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"[ERROR] Features file not found at: {features_path}")

    pipeline = joblib.load(pipeline_path)
    features = joblib.load(features_path)
    print(f"[INFO] Pipeline loaded. Features: {features}")
    return pipeline, features


def predict_single(input_dict, pipeline, feature_list):
    """
    Predict for a single patient input.
    Args:
        input_dict  : dict with feature names as keys
        pipeline    : loaded sklearn Pipeline
        feature_list: list of feature names the model was trained on
    Returns:
        prediction  : int (class label)
        confidence  : float (max probability)
        all_probs   : list of probabilities per class
    """
    df_in      = pd.DataFrame([input_dict]).reindex(columns=feature_list, fill_value=0)
    prediction = int(pipeline.predict(df_in)[0])
    all_probs  = pipeline.predict_proba(df_in)[0].tolist()
    confidence = float(max(all_probs))
    return prediction, confidence, all_probs


def predict_batch(df_input, pipeline, feature_list):
    """
    Predict for a batch (DataFrame) of inputs.
    Args:
        df_input    : pandas DataFrame
        pipeline    : loaded sklearn Pipeline
        feature_list: list of feature names
    Returns:
        predictions : numpy array of predictions
        probabilities: 2D numpy array of class probabilities
    """
    df_in         = df_input.reindex(columns=feature_list, fill_value=0)
    predictions   = pipeline.predict(df_in)
    probabilities = pipeline.predict_proba(df_in)
    return predictions, probabilities


def log_prediction(prediction, confidence, log_dir='logs'):
    """
    Log every prediction to a CSV file for monitoring.
    Args:
        prediction : int class prediction
        confidence : float model confidence
        log_dir    : directory to store log file
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path    = os.path.join(log_dir, 'predictions.csv')
    log_entry   = {
        'timestamp'  : datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'prediction' : prediction,
        'confidence' : round(confidence, 4)
    }
    write_header = not os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=log_entry.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(log_entry)


def load_prediction_log(log_dir='logs'):
    """Load prediction log and return as DataFrame."""
    log_path = os.path.join(log_dir, 'predictions.csv')
    if os.path.exists(log_path):
        return pd.read_csv(log_path)
    return pd.DataFrame(columns=['timestamp', 'prediction', 'confidence'])


if __name__ == '__main__':
    # Example usage
    pipeline, features = load_pipeline('models')

    sample_input = {feat: 0 for feat in features}
    pred, conf, probs = predict_single(sample_input, pipeline, features)

    print(f"\n[PREDICTION]")
    print(f"  Predicted Class  : {pred}")
    print(f"  Confidence       : {conf:.2%}")
    print(f"  Class Probs      : {[round(p, 4) for p in probs]}")

    log_prediction(pred, conf, log_dir='logs')
    print(f"  Logged to        : logs/predictions.csv")
