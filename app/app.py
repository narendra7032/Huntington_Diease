"""
app/app.py
Huntington Disease Prediction — Sprint 4
Streamlit Web Application: Patient input → Model prediction + Monitoring dashboard.

To run:
    streamlit run app/app.py
"""

import os
import sys
import joblib
import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import warnings
warnings.filterwarnings('ignore')

# Add src to path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from predict import predict_single, log_prediction, load_prediction_log

# ── Page Configuration ─────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Huntington Disease Predictor",
    page_icon  = "🧠",
    layout     = "wide"
)

# ── Custom CSS Styling ─────────────────────────────────────────────────────
st.markdown("""
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #c0392b;
        text-align: center;
        padding: 10px 0;
    }
    .subtitle {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 20px;
    }
    .result-box-positive {
        background-color: #fdecea;
        border-left: 6px solid #e74c3c;
        padding: 20px;
        border-radius: 8px;
        font-size: 1.1rem;
    }
    .result-box-negative {
        background-color: #eafaf1;
        border-left: 6px solid #2ecc71;
        padding: 20px;
        border-radius: 8px;
        font-size: 1.1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# ── Load Model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_dir     = os.path.join(os.path.dirname(__file__), '..', 'models')
    pipeline_path = os.path.join(model_dir, 'huntington_pipeline.pkl')
    features_path = os.path.join(model_dir, 'final_features.pkl')
    pipeline      = joblib.load(pipeline_path)
    features      = joblib.load(features_path)
    return pipeline, features

# ── Sidebar Navigation ─────────────────────────────────────────────────────
st.sidebar.image("https://via.placeholder.com/200x80?text=HD+Predictor", width=200)
st.sidebar.title("🧠 HD Predictor")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home & Prediction", "📊 Monitoring Dashboard", "ℹ️ About"]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Innomatics Research Labs**")
st.sidebar.markdown("ML Project — Sprint 4")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: HOME & PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home & Prediction":

    st.markdown('<div class="main-title">🧠 Huntington Disease Stage Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Enter patient clinical data below to predict Huntington Disease diagnosis</div>', unsafe_allow_html=True)
    st.markdown("---")

    # Load model
    try:
        pipeline, features = load_model()
        st.success(f"✅ Model loaded successfully | Features: {len(features)}")
    except FileNotFoundError:
        st.error("⚠️ Model files not found. Please run Sprint 3 first to generate model files.")
        st.info("Expected files: `models/huntington_pipeline.pkl` and `models/final_features.pkl`")
        st.stop()

    st.subheader("📋 Patient Input Form")
    st.markdown("Fill in the patient details below:")

    # ── Dynamic Input Form ─────────────────────────────────────────────────
    input_dict = {}
    cols_per_row = 3
    feature_cols = st.columns(cols_per_row)

    for i, feature in enumerate(features):
        col = feature_cols[i % cols_per_row]
        with col:
            label = feature.replace('_', ' ').title()
            val   = st.number_input(
                label   = label,
                value   = 0.0,
                step    = 0.1,
                format  = "%.2f",
                key     = f"input_{feature}"
            )
            input_dict[feature] = val

    st.markdown("---")

    # ── Predict Button ─────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_btn = st.button("🔍 Predict Diagnosis", use_container_width=True, type="primary")

    if predict_btn:
        with st.spinner("Running prediction..."):
            prediction, confidence, all_probs = predict_single(input_dict, pipeline, features)

        st.markdown("---")
        st.subheader("🎯 Prediction Result")

        col_res1, col_res2 = st.columns(2)

        with col_res1:
            if prediction == 1:
                st.markdown("""
                <div class="result-box-positive">
                    <h3>⚠️ Prediction: POSITIVE</h3>
                    <p>The model predicts a <strong>positive diagnosis</strong> for Huntington Disease.</p>
                    <p>Please consult a specialist for confirmation.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result-box-negative">
                    <h3>✅ Prediction: NEGATIVE</h3>
                    <p>The model predicts a <strong>negative diagnosis</strong> for Huntington Disease.</p>
                    <p>Regular follow-up is still recommended.</p>
                </div>
                """, unsafe_allow_html=True)

        with col_res2:
            st.metric("🎯 Prediction", "Positive" if prediction == 1 else "Negative")
            st.metric("📊 Confidence", f"{confidence:.2%}")
            st.metric("🕐 Timestamp", datetime.datetime.now().strftime("%H:%M:%S"))

        # Confidence bar chart
        st.markdown("#### 📊 Class Probability Distribution")
        classes     = [f"Class {i}" for i in range(len(all_probs))]
        prob_colors = ['#e74c3c' if c == prediction else '#3498db' for c in range(len(all_probs))]

        fig, ax = plt.subplots(figsize=(6, 3))
        bars = ax.bar(classes, all_probs, color=prob_colors, edgecolor='black', linewidth=0.8)
        for bar, val in zip(bars, all_probs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.2%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.2)
        ax.set_ylabel('Probability', fontsize=11)
        ax.set_title('Prediction Confidence per Class', fontsize=12, fontweight='bold')
        st.pyplot(fig)
        plt.close()

        # Log prediction
        log_dir = os.path.join(os.path.dirname(__file__), '..', 'logs')
        log_prediction(prediction, confidence, log_dir=log_dir)
        st.success("✅ Prediction logged for monitoring.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: MONITORING DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Monitoring Dashboard":

    st.markdown('<div class="main-title">📊 Model Monitoring Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")

    log_dir = os.path.join(os.path.dirname(__file__), '..', 'logs')
    log_df  = load_prediction_log(log_dir=log_dir)

    if log_df.empty:
        st.warning("⚠️ No predictions logged yet. Go to Home & Prediction and make some predictions first!")
    else:
        log_df['timestamp'] = pd.to_datetime(log_df['timestamp'])
        log_df['prediction_label'] = log_df['prediction'].map({1: 'Positive', 0: 'Negative'})

        # ── Summary Metrics ────────────────────────────────────────────────
        st.subheader("📌 Summary Statistics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Predictions", len(log_df))
        m2.metric("Positive Cases",    int((log_df['prediction'] == 1).sum()))
        m3.metric("Negative Cases",    int((log_df['prediction'] == 0).sum()))
        m4.metric("Avg Confidence",    f"{log_df['confidence'].mean():.2%}")

        st.markdown("---")
        col1, col2 = st.columns(2)

        # ── Prediction Distribution Pie ────────────────────────────────────
        with col1:
            st.subheader("🥧 Prediction Distribution")
            pred_counts = log_df['prediction_label'].value_counts()
            fig1, ax1 = plt.subplots(figsize=(5, 4))
            ax1.pie(pred_counts, labels=pred_counts.index,
                    autopct='%1.1f%%', colors=['#e74c3c', '#2ecc71'],
                    startangle=90, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
            ax1.set_title('Positive vs Negative Predictions', fontweight='bold')
            st.pyplot(fig1)
            plt.close()

        # ── Confidence Distribution ────────────────────────────────────────
        with col2:
            st.subheader("📈 Confidence Score Distribution")
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            ax2.hist(log_df['confidence'], bins=10, color='steelblue',
                     edgecolor='black', alpha=0.85)
            ax2.axvline(log_df['confidence'].mean(), color='red',
                        linestyle='--', linewidth=2,
                        label=f"Mean: {log_df['confidence'].mean():.2%}")
            ax2.set_xlabel('Confidence Score', fontsize=11)
            ax2.set_ylabel('Count',             fontsize=11)
            ax2.set_title('Model Confidence Distribution', fontweight='bold')
            ax2.legend()
            st.pyplot(fig2)
            plt.close()

        # ── Prediction Log Table ───────────────────────────────────────────
        st.markdown("---")
        st.subheader("📋 Full Prediction Log")
        st.dataframe(log_df.sort_values('timestamp', ascending=False).reset_index(drop=True),
                     use_container_width=True)

        # Download button
        csv_data = log_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label     = "⬇️ Download Prediction Log (CSV)",
            data      = csv_data,
            file_name = "prediction_log.csv",
            mime      = "text/csv"
        )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":

    st.markdown('<div class="main-title">ℹ️ About This Project</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("""
    ## 🧠 Huntington Disease Prediction System

    **Developed as part of the Innomatics Research Labs ML Project (4-Sprint Methodology)**

    ---

    ### 📌 Project Overview
    This application predicts Huntington Disease diagnosis using machine learning.
    It was built across 4 structured sprints:

    | Sprint | Focus |
    |--------|-------|
    | Sprint 1 | Data Understanding & Preprocessing |
    | Sprint 2 | Model Building & Evaluation |
    | Sprint 3 | Optimization & Final Model |
    | Sprint 4 | Deployment & MLOps ← **You are here** |

    ---

    ### 🤖 Model Details
    - **Algorithm:** Random Forest Classifier (Optimized via GridSearchCV)
    - **Features:** Engineered clinical features from patient data
    - **Evaluation:** Accuracy, Precision, Recall, F1 Score, Cross-Validation
    - **Pipeline:** StandardScaler + RandomForestClassifier (end-to-end)

    ---

    ### 🗂️ Project Structure
    ```
    project/
    ├── data/           ← Dataset CSV
    ├── notebooks/      ← Sprint 1, 2, 3, 4 Jupyter Notebooks
    ├── src/
    │   ├── preprocessing.py
    │   ├── train.py
    │   └── predict.py
    ├── models/
    │   ├── huntington_pipeline.pkl
    │   └── final_features.pkl
    ├── app/
    │   └── app.py
    ├── logs/
    │   └── predictions.csv
    ├── requirements.txt
    └── README.md
    ```

    ---

    ### ⚠️ Disclaimer
    This tool is for **educational purposes only**.
    It should NOT be used as a substitute for professional medical advice.
    """)
