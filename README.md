# 🧠 Huntington Disease Prediction — ML Project

A complete end-to-end Machine Learning project built using the **4-Sprint Methodology** at **Innomatics Research Labs**.

---

## 📌 Problem Statement

Predict Huntington Disease diagnosis from clinical patient data using supervised machine learning classification.

---

## 🗂️ Project Structure

```
project/
├── data/
│   └── 1779174579398_Huntington_Disease_Dataset.csv
├── notebooks/
│   ├── ml_project_sprint1.ipynb
│   ├── ml_project_sprint2.ipynb
│   ├── ml_project_sprint3.ipynb
│   └── ml_project_sprint4.ipynb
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

## 🚀 Sprint Overview

| Sprint | Focus Area | Status |
|--------|------------|--------|
| Sprint 1 | Data Understanding & Preprocessing | ✅ Done |
| Sprint 2 | Model Building & Evaluation | ✅ Done |
| Sprint 3 | Optimization & Final Model | ✅ Done |
| Sprint 4 | Deployment & MLOps | ✅ Done |

---

## ⚙️ How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python src/train.py
```

### 3. Run the Streamlit app
```bash
streamlit run app/app.py
```

---

## 🤖 Model Details

| Item | Detail |
|------|--------|
| Algorithm | Random Forest Classifier |
| Tuning | GridSearchCV (5-Fold CV) |
| Pipeline | StandardScaler + RandomForestClassifier |
| Saved as | `.pkl` via joblib |

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Test Accuracy | Refer Sprint 3 notebook |
| F1 Score (Weighted) | Refer Sprint 3 notebook |
| CV Mean F1 | Refer Sprint 3 notebook |

---

## ⚠️ Disclaimer

This project is built for **educational purposes only** as part of the Innomatics Research Labs curriculum.  
It must NOT be used as a substitute for professional medical diagnosis.

---

## 👤 Author

**Student:** Innomatics Research Labs  
**Program:** Applied Machine Learning  
**Framework:** 4-Sprint ML Project Methodology
