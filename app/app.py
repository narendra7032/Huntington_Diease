"""
app/app.py
Huntington Disease Prediction — Sprint 4
Streamlit Web Application
This version trains the model on startup — no .pkl file needed!
Works on Streamlit Cloud deployment.
"""

import os
import csv
import datetime
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
warnings.filterwarnings('ignore')

# ── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Huntington Disease Predictor",
    page_icon  = "🧠",
    layout     = "wide"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
.main-title {
    font-size: 2rem; font-weight: 700;
    color: #c0392b; text-align: center; padding: 10px 0;
}
.result-pos {
    background: #fdecea; border-left: 6px solid #e74c3c;
    padding: 16px; border-radius: 8px; font-size: 1.1rem;
}
.result-neg {
    background: #eafaf1; border-left: 6px solid #2ecc71;
    padding: 16px; border-radius: 8px; font-size: 1.1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Load & Train Model ─────────────────────────────────────────────────────
@st.cache_resource
def load_and_train_model():
    """
    Load dataset, preprocess, feature engineer, train model.
    Cached so it only runs once per session.
    """
    # Find dataset
    possible_paths = [
        'data/Huntington_Disease_Dataset.csv',
        '../data/Huntington_Disease_Dataset.csv',
        'Huntington_Disease_Dataset.csv',
        r'C:\Users\User\OneDrive\Desktop\ml_project\Huntington_Disease_ML_Project\data\Huntington_Disease_Dataset.csv'
    ]

    df = None
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            break

    if df is None:
        return None, None, None, "Dataset not found!"

    # Drop unnecessary columns
    drop_cols = ['Patient_ID','Random_Protein_Sequence','Random_Gene_Sequence',
                 'Gene/Factor','Chromosome_Location','Function','Effect','Category']
    drop_cols = [c for c in drop_cols if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)

    # Handle missing values
    for col in df.select_dtypes(include=['int64','float64']).columns:
        df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include=['object']).columns:
        df[col].fillna(df[col].mode()[0], inplace=True)

    df.drop_duplicates(inplace=True)

    # Label encode
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = le.fit_transform(df[col].astype(str))

    # Split X and y
    target_col = 'Disease_Stage'
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature engineering
    X_train_fe = X_train.copy()
    X_test_fe  = X_test.copy()

    num_cols   = X_train_fe.select_dtypes(include=['int64','float64']).columns.tolist()
    score_cols = [c for c in num_cols if any(k in c.lower()
                  for k in ['score','symptom','decline','capacity','loss','level'])]

    if len(score_cols) >= 2:
        X_train_fe['Total_Score_Sum'] = X_train_fe[score_cols].sum(axis=1)
        X_test_fe['Total_Score_Sum']  = X_test_fe[score_cols].sum(axis=1)
        X_train_fe['Mean_Score']      = X_train_fe[score_cols].mean(axis=1)
        X_test_fe['Mean_Score']       = X_test_fe[score_cols].mean(axis=1)

    cag_col = next((c for c in num_cols if 'cag' in c.lower()), None)
    age_col = next((c for c in num_cols if 'age' in c.lower()), None)
    if cag_col and age_col:
        X_train_fe['CAG_Age_Ratio'] = X_train_fe[cag_col] / (X_train_fe[age_col] + 1)
        X_test_fe['CAG_Age_Ratio']  = X_test_fe[cag_col]  / (X_test_fe[age_col]  + 1)

    final_features = X_train_fe.columns.tolist()

    # Build and train pipeline
    pipeline = Pipeline(steps=[
        ('scaler', StandardScaler()),
        ('model',  RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    pipeline.fit(X_train_fe, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test_fe)
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    return pipeline, final_features, {'accuracy': acc, 'f1': f1}, None


# ── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 🧠 HD Predictor")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home & Prediction", "📊 Monitoring Dashboard", "ℹ️ About"]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Innomatics Research Labs**")
st.sidebar.markdown("ML Project — Sprint 4")

# ── Load Model ─────────────────────────────────────────────────────────────
with st.spinner("🔄 Loading model... Please wait..."):
    pipeline, final_features, metrics, error = load_and_train_model()

# ══════════════════════════════════════════════════════════════════════════
# PAGE 1: HOME & PREDICTION
# ══════════════════════════════════════════════════════════════════════════
if page == "🏠 Home & Prediction":

    st.markdown('<div class="main-title">🧠 Huntington Disease Stage Predictor</div>',
                unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#555;'>Enter patient clinical data to predict Disease Stage</p>",
                unsafe_allow_html=True)
    st.markdown("---")

    if error:
        st.error(f"❌ {error}")
        st.info("Please make sure the dataset CSV is in the data/ folder.")
        st.stop()

    st.success(f"✅ Model loaded successfully | Features: {len(final_features)} | Accuracy: {metrics['accuracy']:.2%} | F1: {metrics['f1']:.4f}")

    st.subheader("📋 Patient Input Form")
    st.markdown("Fill in the patient details below:")

    # Dynamic input form
    input_dict = {}
    cols_per_row = 3
    feature_cols = st.columns(cols_per_row)

    for i, feature in enumerate(final_features):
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

    # Predict button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_btn = st.button("🔍 Predict Disease Stage",
                                use_container_width=True, type="primary")

    if predict_btn:
        with st.spinner("Running prediction..."):
            input_df   = pd.DataFrame([input_dict]).reindex(columns=final_features, fill_value=0)
            prediction = int(pipeline.predict(input_df)[0])
            all_probs  = pipeline.predict_proba(input_df)[0].tolist()
            confidence = float(max(all_probs))

        st.markdown("---")
        st.subheader("🎯 Prediction Result")

        stage_labels = {
            0: ("✅ Stage 0 — Healthy", "No Huntington Disease detected.", "result-neg"),
            1: ("⚠️ Stage 1 — Early Stage", "Early stage Huntington Disease detected.", "result-pos"),
            2: ("⚠️ Stage 2 — Middle Stage", "Middle stage Huntington Disease detected.", "result-pos"),
            3: ("🔴 Stage 3 — Late Stage", "Late stage Huntington Disease detected.", "result-pos")
        }

        label, desc, css_class = stage_labels.get(prediction, ("Unknown", "", "result-neg"))

        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.markdown(f"""
            <div class="{css_class}">
                <h3>{label}</h3>
                <p>{desc}</p>
                <p>Please consult a specialist for confirmation.</p>
            </div>
            """, unsafe_allow_html=True)

        with col_res2:
            st.metric("🎯 Predicted Stage", f"Stage {prediction}")
            st.metric("📊 Confidence", f"{confidence:.2%}")
            st.metric("🕐 Time", datetime.datetime.now().strftime("%H:%M:%S"))

        # Probability bar chart
        st.markdown("#### 📊 Class Probability Distribution")
        fig, ax = plt.subplots(figsize=(8, 3))
        stage_names = [f'Stage {i}' for i in range(len(all_probs))]
        colors = ['#e74c3c' if i == prediction else '#3498db'
                  for i in range(len(all_probs))]
        bars = ax.bar(stage_names, all_probs, color=colors, edgecolor='black')
        for bar, val in zip(bars, all_probs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.2%}', ha='center', fontsize=10, fontweight='bold')
        ax.set_ylim(0, 1.2)
        ax.set_ylabel('Probability')
        ax.set_title('Prediction Confidence per Class', fontweight='bold')
        st.pyplot(fig)
        plt.close()

        # Log prediction
        log_dirs = ['logs', '../logs',
                    r'C:\Users\User\OneDrive\Desktop\ml_project\Huntington_Disease_ML_Project\logs']
        for log_dir in log_dirs:
            try:
                os.makedirs(log_dir, exist_ok=True)
                log_path = os.path.join(log_dir, 'predictions.csv')
                entry = {
                    'timestamp'  : datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'prediction' : prediction,
                    'confidence' : round(confidence, 4)
                }
                write_header = not os.path.exists(log_path)
                with open(log_path, 'a', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=entry.keys())
                    if write_header:
                        writer.writeheader()
                    writer.writerow(entry)
                break
            except:
                continue

        st.success("✅ Prediction logged successfully!")

# ══════════════════════════════════════════════════════════════════════════
# PAGE 2: MONITORING DASHBOARD
# ══════════════════════════════════════════════════════════════════════════
elif page == "📊 Monitoring Dashboard":

    st.markdown('<div class="main-title">📊 Model Monitoring Dashboard</div>',
                unsafe_allow_html=True)
    st.markdown("---")

    if metrics:
        m1, m2, m3 = st.columns(3)
        m1.metric("✅ Model Accuracy", f"{metrics['accuracy']:.2%}")
        m2.metric("📐 F1 Score",       f"{metrics['f1']:.4f}")
        m3.metric("🌲 Algorithm",      "Random Forest")
        st.markdown("---")

    # Try to load prediction log
    log_df = None
    log_paths = ['logs/predictions.csv', '../logs/predictions.csv',
                 r'C:\Users\User\OneDrive\Desktop\ml_project\Huntington_Disease_ML_Project\logs\predictions.csv']
    for lp in log_paths:
        if os.path.exists(lp):
            log_df = pd.read_csv(lp)
            break

    if log_df is None or log_df.empty:
        st.warning("⚠️ No predictions logged yet. Go to Home & Prediction and make some predictions first!")
    else:
        log_df['Stage_Label'] = 'Stage ' + log_df['prediction'].astype(str)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Predictions", len(log_df))
        m2.metric("Unique Stages",     log_df['prediction'].nunique())
        m3.metric("Avg Confidence",    f"{log_df['confidence'].mean():.2%}")
        m4.metric("Max Confidence",    f"{log_df['confidence'].max():.2%}")

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🥧 Prediction Distribution")
            pred_counts = log_df['Stage_Label'].value_counts()
            fig1, ax1 = plt.subplots(figsize=(5, 4))
            colors = sns.color_palette('Set2', len(pred_counts))
            ax1.pie(pred_counts, labels=pred_counts.index,
                    autopct='%1.1f%%', colors=colors, startangle=90,
                    wedgeprops={'edgecolor': 'white', 'linewidth': 2})
            ax1.set_title('Stage Distribution', fontweight='bold')
            st.pyplot(fig1); plt.close()

        with col2:
            st.subheader("📈 Confidence Distribution")
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            ax2.hist(log_df['confidence'], bins=8, color='steelblue',
                     edgecolor='black', alpha=0.85)
            ax2.axvline(log_df['confidence'].mean(), color='red',
                        linestyle='--', linewidth=2,
                        label=f"Mean: {log_df['confidence'].mean():.2%}")
            ax2.set_xlabel('Confidence'); ax2.set_ylabel('Count')
            ax2.set_title('Confidence Distribution', fontweight='bold')
            ax2.legend()
            st.pyplot(fig2); plt.close()

        st.markdown("---")
        st.subheader("📋 Prediction Log")
        st.dataframe(log_df.sort_values('timestamp', ascending=False)
                     .reset_index(drop=True), use_container_width=True)

        csv_data = log_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Log (CSV)", csv_data,
                           "prediction_log.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════
# PAGE 3: ABOUT
# ══════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":

    st.markdown('<div class="main-title">ℹ️ About This Project</div>',
                unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
    ## 🧠 Huntington Disease Prediction System

    **Developed at Innomatics Research Labs — 4-Sprint ML Methodology**

    ---

    ### 📌 Project Overview

    | Sprint | Focus |
    |--------|-------|
    | Sprint 1 | Data Understanding & Preprocessing |
    | Sprint 2 | Model Building & Evaluation |
    | Sprint 3 | Optimization & Final Model |
    | Sprint 4 | Deployment & MLOps ← You are here |

    ---

    ### 🤖 Model Details
    - **Algorithm:** Random Forest Classifier
    - **Features:** 15 engineered clinical features
    - **Target:** Disease Stage (0=Healthy, 1=Early, 2=Middle, 3=Late)
    - **Pipeline:** StandardScaler + RandomForestClassifier

    ---

    ### 🔗 GitHub Repository
    [github.com/narendra7032/huntington-disease-ml](https://github.com/narendra7032/huntington-disease-ml)

    ---

    ### ⚠️ Disclaimer
    This tool is for **educational purposes only**.
    Not a substitute for professional medical advice.
    """)
