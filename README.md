# Medical Insurance Cost Prediction (MongoDB + Machine Learning)

A data science project that ingests medical insurance policyholder records into MongoDB via PyMongo, runs exploratory aggregation pipelines, trains regression and classification models, and records evaluation metrics in both MongoDB and local report files.

---

## 1. Project Overview

- **Storage & Query Layer:** MongoDB database (`insurance_db`) with `policyholders` (raw records) and `model_results` (evaluation runs).
- **Dual Machine Learning Tasks:**
  - **Regression:** Predict continuous medical charges using Linear Regression and Random Forest Regressor.
  - **Classification:** Predict whether an individual incurs High vs Low costs relative to the population median using Logistic Regression and Decision Tree Classifier.
- **Evaluation:** Evaluated on held-out test data using R², MAE, RMSE, Accuracy, Precision, Recall, F1 score, and Confusion Matrices.
- **Visuals:** 11 evaluation charts exported to `outputs/` and live dashboard visualizations.

---

## 2. Prerequisites

- **Python:** 3.10 or 3.11
- **MongoDB:** Local MongoDB instance (`mongodb://localhost:27017`) or a free MongoDB Atlas cluster URI.

---

## 3. Installation & Setup

### Step 1: Clone or open workspace
```bash
cd mongo_project
```

### Step 2: Create and activate virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install dependencies
```bash
python -m pip install -r requirements.txt
```

### Step 4: Configure environment variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Default contents:
```env
MONGO_URI=mongodb://localhost:27017
```
*(If using MongoDB Atlas, replace `mongodb://localhost:27017` with your Atlas SRV connection string).*

---

## 4. Dataset

The dataset used is the standard **Medical Cost Personal Datasets** by Brett Lantz (Kaggle).
- Location: `data/insurance.csv`
- Records: 1,338 policyholders, 7 features (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`).
- Data hygiene: Cleaned within the pipeline by dropping 1 known duplicate row (1,337 final records) with zero missing entries.

If `data/insurance.csv` is missing, download it directly from Kaggle and place it inside `data/`:
[https://www.kaggle.com/datasets/mirichoi0218/insurance](https://www.kaggle.com/datasets/mirichoi0218/insurance)

---

## 5. How to Run

### Option A: Run Full Pipeline via Command Line
Executes data ingestion, indexing, aggregations, preprocessing, model training, evaluation, MongoDB persistence, and chart generation in one command:
```bash
python run_all.py
```

### Option B: Interactive Jupyter Notebook
Launch Jupyter Notebook to view and run each step interactively with visual plots and Markdown explanations:
```bash
jupyter notebook notebooks/insurance_project.ipynb
```

### Option C: Live Model Dashboard
Start the local web server from the project folder:
```powershell
python -m app.server
```
Open `http://127.0.0.1:8000` in a browser. MongoDB must be running and reachable through `MONGO_URI`. The dashboard stores the selected data in the `dashboard_policyholders` collection, reads it back from MongoDB for training and evaluation, and stores each run's metrics in `model_results`. A new dashboard evaluation replaces the contents of `dashboard_policyholders`; it does not delete or change the full-pipeline `policyholders` collection. Evaluation documents remain in `model_results` as run history.

The dashboard loads `data/insurance.csv` automatically when opened and displays its model results and visualizations. To evaluate another dataset, choose a CSV file from your computer and select **Run models on selected CSV**. It must include `age`, `sex`, `bmi`, `children`, `smoker`, `region`, and `charges`. Metrics and all four dashboard visualizations are generated from the active dataset; invalid or too-small datasets display an error. With no upload selected, the dashboard uses the default CSV. Stop the local server with `Ctrl+C`.

Keep the server running while using the dashboard. Do not open `index.html` directly or use VS Code Live Server; those do not provide the Python `/api/benchmark` model endpoint. Use `python run_all.py` to run the separate full ingestion, MongoDB aggregation, persistence, and chart-generation pipeline.

---

## 6. Project Structure

```
mongo_project/
├── app/
│   └── server.py                # Local HTTP server and /api/benchmark endpoint
├── data/
│   └── insurance.csv            # 1,338 policyholder records
├── notebooks/
│   └── insurance_project.ipynb  # Complete notebook running top to bottom
├── src/
│   ├── __init__.py
│   ├── config.py                # Environment loading and palette configuration
│   ├── db_utils.py              # PyMongo connection, queries, aggregations, results persistence
│   ├── preprocess.py            # MongoDB data fetch, duplicate removal, encoding, train/test split, scaling
│   ├── models.py                # Model builders and training routines
│   └── evaluate.py              # Metrics, comparison tables, and chart generator
├── outputs/                     # Generated charts (.png) and results (.csv)
│   ├── 01_charges_distribution.png
│   ├── 02_smoker_vs_charges.png
│   ├── 03_age_vs_charges.png
│   ├── 04_bmi_vs_charges.png
│   ├── 05_region_avg_charges.png
│   ├── 06_correlation_heatmap.png
│   ├── 07_actual_vs_predicted.png
│   ├── 08_confusion_matrix_DecisionTreeClassifier.png
│   ├── 08_confusion_matrix_LogisticRegression.png
│   ├── 09_feature_importance.png
│   ├── 10_model_comparison.png
│   ├── regression_results.csv
│   └── classification_results.csv
├── styles/
│   └── tokens.css               # Design tokens (colors, fonts, spacing)
├── tests/
│   └── test_live_evaluation.py  # Unit tests for dashboard dataset evaluation
├── .env.example                 # Template for database URI
├── index.html                   # Live model dashboard UI
├── requirements.txt             # Python package dependencies
├── run_all.py                   # Automated end-to-end execution script
└── README.md                    # Project documentation
```

---

## 7. Model Performance Results

Models were evaluated on a held-out test set (268 samples, 20% split) with `random_state=42`. Continuous scaling was fit solely on the training partition to ensure zero data leakage.

### Regression Task (Target: `charges`)
| Model | R² Score | MAE ($) | RMSE ($) |
|---|---|---|---|
| **RandomForestRegressor** | **0.8909** | **$2,507.13** | **$4,478.10** |
| LinearRegression | 0.8069 | $4,177.05 | $5,956.34 |

### Classification Task (Target: `high_cost` > $9,386.16)
| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **DecisionTreeClassifier** | **94.03%** | **0.9917** | **0.8881** | **0.9370** |
| LogisticRegression | 90.67% | 0.8978 | 0.9179 | 0.9077 |

---

## 8. Key Analytical Insights

1. **Smokers pay ~3.8 times more:** Mean charges for smokers stand at **$32,050.23**, compared to **$8,434.27** for non-smokers.
2. **Feature dominance:** Smoking status represents **62.8%** of total predictive importance in the Random Forest model, followed by `bmi` and `age`.
3. **Compound Risk:** When individuals with BMI $\ge 30$ (obesity threshold) also smoke, charges increase sharply compared to non-smokers of the same body mass.
4. **Regional differences:** Southeast policyholders average the highest medical charges ($14,735.41), while the Southwest averages the lowest ($12,346.94).
