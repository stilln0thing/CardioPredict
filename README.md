# CardioPredict 🫀

**Heart Disease Prediction System** — a machine learning web application that combines hybrid feature selection (Mutual Information + Recursive Feature Elimination) with a soft-voting ensemble to estimate the likelihood of heart disease from 13 clinical parameters.

> ⚠️ **Disclaimer:** This project is for educational and research purposes only. It is **not** a medical diagnosis, clinical decision-support tool, or substitute for professional medical advice.

---

## ✨ Highlights

- **Hybrid ML pipeline** — median imputation → Mutual Information feature ranking → RFE → soft-voting ensemble of Logistic Regression, Random Forest, and SVM.
- **Live multi-model comparison** — runs the same patient through all three models (Logistic Regression, Random Forest, and the Hybrid Ensemble) and shows side-by-side probabilities.
- **Real dataset cases** — one-click presets with known UCI ground-truth outcomes to demonstrate correct predictions during a demo.
- **Interactive result panel** — animated probability gauge, risk category (Low / Moderate / High), key contributing observations, and copyable result summary.
- **Staged analysis loader** — visual walkthrough of the ML pipeline while a prediction is being generated.
- **Evaluation dashboard** — performance table, metric cards, confusion matrices, ROC curves, and click-to-zoom graph lightbox.
- **Research documentation** — report and reference papers included in [`ref/`](ref/).

---

## 🧠 How It Works

```text
Patient inputs (13 features)
        │
        ▼
Median Imputation (missing values)
        │
        ▼
SelectKBest — Mutual Information (top 10 features)
        │
        ▼
Recursive Feature Elimination with Random Forest (top 7 features)
        │
        ▼
Soft-Voting Ensemble
  ├── Logistic Regression
  ├── Random Forest (balanced class weights)
  └── SVM (RBF, probability estimates)
        │
        ▼
Predicted class + estimated probability
```

### Dataset

- **Source:** [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (id = 45, via `ucimlrepo`)
- **Records:** 303 (after removing rows with missing targets)
- **Target:** `0` = no disease, `1` = disease present (original values 1–4 grouped as disease)
- **Features (13):** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`
- **Split:** 80:20 stratified train/test, `random_state = 42`

### Model Performance (held-out test set)

| Metric | Logistic Regression | Random Forest | Hybrid MI + RFE + Ensemble |
| --- | :---: | :---: | :---: |
| Accuracy | 86.89% | **88.52%** | **88.52%** |
| Precision | 81.25% | 81.82% | **86.21%** |
| Recall | 92.86% | **96.43%** | 89.29% |
| Specificity | 81.82% | 81.82% | **87.88%** |
| F1-Score | 86.67% | **88.52%** | 87.72% |
| ROC-AUC | 95.24% | **95.62%** | 94.91% |

**Selected features (Hybrid model):** Chest Pain Type (`cp`), Resting Blood Pressure (`trestbps`), Cholesterol (`chol`), Maximum Heart Rate (`thalach`), ST Depression (`oldpeak`), Major Vessels (`ca`), Thalassemia (`thal`).

Full metrics and cross-validation results are stored in [`backend/artifacts/metrics.json`](backend/artifacts/metrics.json).

---

## 🛠 Tech Stack

| Layer | Tools |
| --- | --- |
| **Frontend** | React 19, Vite, plain CSS |
| **Backend** | Python 3.12, Flask, Flask-CORS, Gunicorn-ready |
| **Machine Learning** | scikit-learn 1.9.1, pandas, NumPy, joblib, matplotlib |
| **Dataset** | `ucimlrepo` (UCI Heart Disease, id 45) |

---

## 📁 Project Structure

```text
heart-disease-project/
├── backend/
│   ├── app.py                    # Flask API serving predictions from all 3 models
│   ├── train.py                  # Trains, evaluates, and saves models + graphs
│   ├── requirements.txt
│   ├── artifacts/
│   │   ├── heart_model.joblib              # Hybrid ensemble pipeline
│   │   ├── logistic_model.joblib
│   │   ├── random_forest_model.joblib
│   │   ├── metrics.json
│   │   └── *.png                           # Evaluation graphs
│   └── tests/
├── frontend/
│   ├── src/
│   │   ├── App.jsx               # Main application UI
│   │   ├── App.css               # Styling and animations
│   │   └── main.jsx
│   ├── public/
│   │   ├── graphs/               # Graphs served to the UI
│   │   └── CardioPredict.png
│   ├── package.json
│   └── vite.config.js
├── ref/                          # Research documentation and references
│   ├── CardioPredict_Research_Documentation.pdf
│   ├── CardioPredict_Research_Documentation.docx
│   ├── Research2.pdf
│   └── Research3.pdf
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.12+ (3.10+ should work)
- Node.js 20+ and npm

### 1. Backend setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The API starts at `http://127.0.0.1:5000`.

> **Note:** `scikit-learn` is pinned to `1.9.1` to match the saved model artifacts. If you retrain, you can regenerate all artifacts with `python train.py` (requires internet access to fetch the UCI dataset).

### 2. Frontend setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

The frontend defaults to `http://127.0.0.1:5000` for the backend. To point it elsewhere, create a `.env` file:

```env
VITE_API_URL=http://localhost:5000
```

or the full endpoint:

```env
VITE_API_URL=http://localhost:5000/api/predict-all
```

### 3. Production build

```bash
cd frontend
npm run build
```

The optimized static build is written to `frontend/dist/`.

---

## 🔌 API Reference

Base URL: `http://127.0.0.1:5000`

### `GET /api/health`

Health check and loaded model list.

```json
{
  "status": "healthy",
  "model_loaded": true,
  "models_loaded": ["logistic", "random_forest", "hybrid"],
  "message": "Prediction API is ready."
}
```

### `GET /api/metrics`

Returns the contents of `backend/artifacts/metrics.json`.

### `POST /api/predict`

Predict with a single model. The optional `model` field defaults to `hybrid` and accepts `logistic`, `random_forest`, or `hybrid`.

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hybrid",
    "age": 58, "sex": 1, "cp": 3, "trestbps": 132,
    "chol": 224, "fbs": 0, "restecg": 2, "thalach": 173,
    "exang": 0, "oldpeak": 3.2, "slope": 1, "ca": 2, "thal": 7
  }'
```

```json
{
  "status": "success",
  "model": "hybrid",
  "model_name": "Hybrid MI + RFE + Ensemble",
  "prediction": 1,
  "result": "Higher likelihood of heart disease",
  "estimated_probability": 0.6549,
  "message": "This is an academic machine-learning prediction, not a medical diagnosis or clinical risk assessment."
}
```

### `POST /api/predict-all`

Runs all three models on the same input and returns results keyed by model.

```json
{
  "status": "success",
  "default_model": "hybrid",
  "results": {
    "logistic": { "...": "..." },
    "random_forest": { "...": "..." },
    "hybrid": { "...": "..." }
  },
  "message": "..."
}
```

**Error responses:** `400` for invalid JSON, missing features, non-numeric/infinite values, or an unknown `model`; `500` if prediction fails.

---

## 🖥 Using the Demo

1. Scroll to **Try the Prediction System**.
2. Pick a **known dataset case** preset (No disease / Borderline / High risk) — or enter your own 13 values.
3. Click **Predict Heart Disease**.
4. Watch the staged analysis, then review:
   - the **probability gauge** and risk category,
   - **key observations** from the submitted inputs,
   - the **known dataset outcome** and whether the model matched it,
   - the **same patient, three models** comparison cards (click any card to inspect it in the result panel).
5. Expand **View submitted inputs** or use **Copy result summary** as needed.

Other sections: project overview, methodology flowchart, performance dashboard, and clickable evaluation graphs (lightbox zoom).

---

## 🔭 Future Work

- External validation on larger and more diverse datasets
- Hyperparameter tuning and nested cross-validation
- Model-driven explainability (e.g., SHAP) instead of heuristic observations
- Deployment with authentication, rate limiting, and audit logging
- Calibration and threshold selection for screening-oriented use cases

---

## 📚 Documentation

- Research report: [`ref/CardioPredict_Research_Documentation.pdf`](ref/CardioPredict_Research_Documentation.pdf)
- Supporting papers: [`ref/Research2.pdf`](ref/Research2.pdf), [`ref/Research3.pdf`](ref/Research3.pdf)

---

## ⚖️ Academic Use & Limitations

The models are trained on a small public dataset (303 records) using a single 80:20 split. Reported metrics are preliminary and do not establish clinical effectiveness. Predictions are estimates from a machine learning model and must not be used for real medical decisions.
