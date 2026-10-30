# AGENT BRIEF: Medical Insurance Cost Prediction (MongoDB + PyMongo + ML)

> Give this file to the coding agent as the single source of truth. Build exactly what is described here. If something is ambiguous, choose the simplest option and note the assumption in `README.md`.

---

## 1. Goal

Build a classroom-level data science project that:

1. Stores the user provided dataset in **MongoDB using PyMongo**.
2. Queries and aggregates the data from MongoDB.
3. Trains **machine learning models** for two tasks:
   - **Regression:** predict `charges` (Linear Regression, Random Forest Regressor)
   - **Classification:** predict High vs Low cost (Logistic Regression, Decision Tree)
4. Evaluates with **all** of these metrics: **R², MAE** (regression) and **Accuracy, Precision, Recall, F1** (classification).
5. Saves model results back into MongoDB.
6. Produces charts and a notebook that can be presented in a classroom and used to write a report.

Priority: **simple, correct, easy to explain.** Do not over-engineer.

---

## 2. Tech Stack

- Python 3.10+
- MongoDB Atlas (URI via environment variable)
- `pymongo`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyter`, `python-dotenv`

`requirements.txt`:
```
pymongo>=4.6
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.13
jupyter>=1.0
python-dotenv>=1.0
```

---

## 3. Folder Structure (create exactly this)

```
insurance-ml-mongodb/
├── notebooks/
│   └── insurance_project.ipynb  # main deliverable, runs top to bottom
├── src/
│   ├── __init__.py
│   ├── config.py                # constants, env loading
│   ├── db_utils.py              # Mongo connection, load, queries, aggregations
│   ├── preprocess.py            # cleaning, encoding, scaling, split
│   ├── models.py                # model builders + training
│   └── evaluate.py              # metrics, plots, save results
├── outputs/                     # charts (png) and results (csv)
├── .env.example                 # MONGO_URI=mongodb://localhost:27017
├── requirements.txt
├── run_all.py                   # runs full pipeline from command line
└── README.md
```

---

## 4. Dataset

File: `data/insurance.csv` (1,338 rows, 7 columns, no missing values, 1 known duplicate row).

| Column | Type | Notes |
|---|---|---|
| age | int | |
| sex | str | male / female |
| bmi | float | |
| children | int | |
| smoker | str | yes / no |
| region | str | northeast, northwest, southeast, southwest |
| charges | float | regression target |

If the file is missing, print a clear message telling the user to download it from Kaggle and place it in `data/`. Do not fabricate data.

---

## 5. Configuration (`src/config.py`)

```python
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = "insurance_db"
RAW_COLLECTION = "policyholders"
RESULTS_COLLECTION = "model_results"
CSV_PATH = "data/insurance.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2
OUTPUT_DIR = "outputs"
```

Load `.env` using `python-dotenv`. Never hardcode credentials.

---

## 6. MongoDB Design and Implementation (`src/db_utils.py`)

**Database:** `insurance_db`

| Collection | Purpose |
|---|---|
| `policyholders` | Raw rows from the CSV, one document per row |
| `model_results` | One document per trained model with metrics |

**Document example:**
```json
{ "age": 19, "sex": "female", "bmi": 27.9, "children": 0,
  "smoker": "yes", "region": "southwest", "charges": 16884.92 }
```

**Functions to implement:**

| Function | Behavior |
|---|---|
| `get_client()` | Returns `MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)`; pings server and raises a friendly error if unreachable |
| `get_db()` | Returns the `insurance_db` database |
| `load_csv_to_mongo(csv_path, drop_existing=True)` | Reads CSV with pandas, converts to records, `insert_many` into `policyholders`. Idempotent: drops/clears first so reruns do not duplicate. Returns inserted count |
| `fetch_dataframe()` | `find({}, {"_id": 0})` into a pandas DataFrame |
| `create_indexes()` | `create_index("smoker")` and `create_index("region")` |
| `query_smokers()` | `find({"smoker": "yes"})` and return count |
| `count_by_filter(filter_dict)` | `count_documents` wrapper |
| `agg_avg_charges_by_smoker()` | `$group` by `smoker`, avg charges, count |
| `agg_avg_charges_by_region()` | `$group` by `region`, avg charges, sorted desc |
| `agg_by_age_group()` | `$bucket` on `age` with boundaries `[18, 30, 40, 50, 65]` (default label "65+"), output avg bmi, avg charges, count |
| `demo_update_delete()` | Example `update_one` (e.g., set a test flag on one doc) and `delete_one` on a dummy inserted doc, so the original data is not damaged |
| `save_model_result(result_dict)` | Adds `timestamp` and `insert_one` into `model_results` |
| `get_all_results()` | Returns all results as a DataFrame |

Acceptance: after loading, `count_documents({})` equals the CSV row count (1,338).

---

## 7. Preprocessing (`src/preprocess.py`)

Follow this order:

1. Fetch DataFrame **from MongoDB** (not directly from CSV) to prove the DB is in the pipeline.
2. Check and print missing values and duplicates. **Drop duplicate rows** and report how many were removed.
3. Create classification label: `high_cost = (charges > median(charges)).astype(int)`.
   - Compute the median on the cleaned full data and print it.
4. Encode:
   - `sex`: male=1, female=0
   - `smoker`: yes=1, no=0
   - `region`: one-hot with `pd.get_dummies(drop_first=True)`
5. Define feature matrix `X` = all columns **except `charges` and `high_cost`**.
   - **Data leakage rule:** `charges` must never be in `X`, for either task.
6. Split with `train_test_split(test_size=0.2, random_state=42)`.
   - Regression: plain split.
   - Classification: `stratify=y_class`.
7. Scale `age`, `bmi`, `children` with `StandardScaler`.
   - **Fit on the training set only**, then transform the test set.
   - Use scaled data for Linear/Logistic Regression. Tree-based models can use the same data (scaling does not hurt).

Expose a function `prepare_data()` that returns a dict with `X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test, feature_names, scaler, median_charges`.

---

## 8. Models (`src/models.py`)

| Task | Model | Settings |
|---|---|---|
| Regression | `LinearRegression()` | defaults |
| Regression | `RandomForestRegressor` | `n_estimators=200, max_depth=8, random_state=42` |
| Classification | `LogisticRegression` | `max_iter=1000, random_state=42` |
| Classification | `DecisionTreeClassifier` | `max_depth=5, random_state=42` |

Provide `train_regression_models(data)` and `train_classification_models(data)` returning dicts of fitted models.

Optional (only if time permits, behind a flag `TUNE=False`): `GridSearchCV` on Random Forest and Decision Tree.

---

## 9. Evaluation (`src/evaluate.py`)

**Regression metrics (on test set):** R² (`r2_score`), MAE (`mean_absolute_error`). Optionally RMSE as an extra.

**Classification metrics (on test set):** Accuracy, Precision, Recall, F1 (binary, positive class = high cost), plus confusion matrix.

**Functions:**
- `evaluate_regression(model, X_test, y_test)` returns dict `{r2, mae}`
- `evaluate_classification(model, X_test, y_test)` returns dict `{accuracy, precision, recall, f1, confusion_matrix}`
- `build_comparison_tables(...)` returns two DataFrames: regression table and classification table
- Each result saved to MongoDB with this schema:

```json
{
  "model_name": "RandomForestRegressor",
  "task": "regression",
  "metrics": { "r2": 0.86, "mae": 2500.1 },
  "params": { "n_estimators": 200, "max_depth": 8 },
  "train_rows": 1069,
  "test_rows": 268,
  "timestamp": "ISO datetime"
}
```

**Charts (save as PNG in `outputs/`, 150 dpi, titled and labeled):**

| File | Content |
|---|---|
| `01_charges_distribution.png` | Histogram of charges |
| `02_smoker_vs_charges.png` | Boxplot or bar: charges by smoker |
| `03_age_vs_charges.png` | Scatter, colored by smoker |
| `04_bmi_vs_charges.png` | Scatter, colored by smoker |
| `05_region_avg_charges.png` | Bar chart from the Mongo aggregation |
| `06_correlation_heatmap.png` | Heatmap of numeric/encoded features |
| `07_actual_vs_predicted.png` | Best regression model, with the y=x line |
| `08_confusion_matrix_<model>.png` | One per classifier |
| `09_feature_importance.png` | Random Forest importances, horizontal bar |
| `10_model_comparison.png` | Side-by-side metric comparison |

Also export `outputs/regression_results.csv` and `outputs/classification_results.csv`.

---

## 10. Notebook (`notebooks/insurance_project.ipynb`)

Must run top to bottom without errors. Use markdown headers matching the report sections so content can be copied into the report:

1. Introduction
2. Project Objective
3. Dataset Description (`head()`, `info()`, `describe()`)
4. MongoDB / PyMongo Implementation (connect, load, count, queries, 3 aggregations, indexes, update/delete demo, print outputs)
5. Data Preprocessing
6. Exploratory Analysis (charts 01 to 06)
7. Model Implementation (regression, then classification)
8. Evaluation Results (tables, charts 07 to 10)
9. Saving Results to MongoDB (show `model_results` contents)
10. Conclusion (auto-fill with best model names; leave short text cells explaining findings, limitations, future work)

The notebook should call functions from `src/` rather than duplicate code. Add a short markdown explanation above each code cell, written in simple language suitable for students.

---

## 11. `run_all.py`

Runs the full pipeline: connect, load CSV, create indexes, run aggregations (print), preprocess, train, evaluate, save results to MongoDB, save charts and CSVs. Print a final summary table of all 6 metrics. Exit with a clear message on failure (for example, MongoDB not running or CSV not found).

---

## 12. README.md

Include: project description, prerequisites (Python, MongoDB or Atlas), setup steps (venv, `pip install -r requirements.txt`, copy `.env.example` to `.env`), how to download and place the dataset, how to run (`python run_all.py` and the notebook), folder structure, and a short results section placeholder.

---

## 13. Expected Results (sanity check only, do not hardcode)

| Model | Expected range |
|---|---|
| Linear Regression | R² about 0.72 to 0.78, MAE about 4,000 |
| Random Forest Regressor | R² about 0.84 to 0.88, MAE about 2,500 |
| Logistic Regression | Accuracy about 0.88 to 0.92 |
| Decision Tree | Accuracy about 0.88 to 0.93 |

If results are far outside these ranges, check for leakage, wrong encoding, or scaler fit on test data.

Expected insight: `smoker` is the most important feature, followed by `age` and `bmi`.

---

## 14. Rules and Constraints

- **No data leakage:** `charges` never in features. Scaler fit on train only.
- Use the **same train/test split and `random_state=42`** for every model of the same task.
- Read data **from MongoDB** for modeling; do not bypass the database.
- Keep code readable: docstrings on every function, short comments, meaningful names.
- Do not use deep learning or extra libraries beyond the listed stack.
- Do not modify the raw collection permanently during the update/delete demo.
- Handle errors gracefully (Mongo down, file missing).
- Keep everything runnable on a normal student laptop.

---

## 15. Build Order for the Agent

1. Create the folder structure, `requirements.txt`, `.env.example`, `config.py`.
2. Implement `db_utils.py` and test connection, load, count, queries, aggregations.
3. Implement `preprocess.py` and verify shapes, no leakage, correct encoding.
4. Implement `models.py` and `evaluate.py`; verify all 6 metrics are produced.
5. Implement chart generation and results saving to MongoDB.
6. Implement `run_all.py` and run it end to end.
7. Build the notebook using the `src` functions.
8. Write `README.md`.
9. Final check against the Definition of Done.

---

## 16. Definition of Done

- [ ] `python run_all.py` runs end to end with no errors
- [ ] MongoDB `policyholders` count equals CSV row count (1,338)
- [ ] At least 3 queries and 3 aggregations demonstrated, plus indexes and an update/delete demo
- [ ] Duplicates removed and reported; no missing values confirmed
- [ ] No leakage; scaler fit on train only; stratified split for classification
- [ ] 4 models trained; **R², MAE, Accuracy, Precision, Recall, F1** all reported
- [ ] Results saved in `model_results` and exported to CSV
- [ ] 10 charts saved in `outputs/`
- [ ] Notebook runs top to bottom and follows the report section headings
- [ ] README explains setup and execution
- [ ] Short summary printed: best regression model, best classifier, top feature

---


