# WEBSITE BRIEF: Dynamic Insurance Cost Prediction Website

> Give this file to the coding agent **together with** `AGENT_BRIEF.md` (the ML + MongoDB pipeline) and `DESIGN_RULES.md` (the UI rules). This brief covers only the dynamic website. The website must reuse the existing `src/` code and MongoDB data, not duplicate them.

---

## 1. Goal

Build a dynamic website for the Medical Insurance Cost Prediction project that:

1. Lets a visitor enter their details and get a **live predicted insurance cost** and a **High/Low cost classification** from the trained models.
2. Shows **live data from MongoDB**: aggregations, dataset stats and stored model results.
3. Displays model evaluation metrics (R², MAE, Accuracy, Precision, Recall, F1) read from the `model_results` collection.
4. Explains the project clearly (objective, dataset, architecture) for a classroom presentation.

Priority: **works reliably in a live demo, clean human-made design, simple code that a student can explain.**

---

## 2. Tech Stack

| Layer | Choice |
|---|---|
| Backend | **FastAPI** + Uvicorn |
| Database access | **PyMongo** (reuse `src/db_utils.py`) |
| ML serving | Saved scikit-learn models loaded with **joblib** |
| Frontend | Plain **HTML + CSS + vanilla JavaScript** (no React, no build step) |
| Charts | **Chart.js** (self-hosted or CDN), restyled per `DESIGN_RULES.md` |
| Validation | Pydantic models |
| Config | `.env` with `MONGO_URI` |

Add to `requirements.txt`:
```
fastapi>=0.110
uvicorn[standard]>=0.27
joblib>=1.3
pydantic>=2.5
```

---

## 3. Prerequisite: Save Trained Artifacts

The website must not retrain on every request. Update the existing pipeline (`run_all.py` / `src/models.py`) so that after training it saves:

```
models/
├── linear_regression.joblib
├── random_forest_regressor.joblib
├── logistic_regression.joblib
├── decision_tree.joblib
├── scaler.joblib
├── feature_columns.json      # exact ordered list of feature names after encoding
└── meta.json                 # median_charges, best_regression_model, best_classifier, trained_at
```

Rules:
- `feature_columns.json` defines the exact column order used for training. Prediction input must be rebuilt in that same order.
- The same `StandardScaler` used in training must be used for prediction. Apply it to `age`, `bmi`, `children` only.
- If `models/` is missing at server start, the app must show a clear message: "Run `python run_all.py` first".

---

## 4. Updated Folder Structure

```
insurance-ml-mongodb/
├── (existing files from AGENT_BRIEF.md)
├── models/                      # saved artifacts (Section 3)
├── app/
│   ├── main.py                  # FastAPI app, routes, startup
│   ├── schemas.py               # Pydantic request/response models
│   ├── predictor.py             # load artifacts, build input row, predict
│   ├── services.py              # wrappers around src/db_utils.py for the API
│   └── static/
│       ├── index.html
│       ├── predict.html
│       ├── insights.html
│       ├── models.html
│       ├── about.html
│       ├── css/
│       │   ├── tokens.css       # from DESIGN_RULES.md
│       │   └── styles.css
│       ├── js/
│       │   ├── api.js           # fetch helpers
│       │   ├── predict.js
│       │   ├── insights.js
│       │   └── models.js
│       └── img/
└── run_server.py                # starts uvicorn
```

Run command: `python run_server.py` (serves on `http://127.0.0.1:8000`).

---

## 5. Pages

| Page | Route | Content |
|---|---|---|
| Home | `/` | One-line project statement, the key finding pulled live from MongoDB (smoker vs non-smoker average charges), dataset size, link to Predict. Asymmetric editorial layout, no card grid. |
| Predict | `/predict` | Form + live result (details in Section 7) |
| Insights | `/insights` | Live charts from MongoDB aggregations (Section 8) |
| Models | `/models` | Metrics tables and charts from `model_results` (Section 9) |
| About | `/about` | Objective, dataset description, architecture diagram, tech stack, limitations |

Shared header with simple text navigation; shared footer with project credit.

---

## 6. API Endpoints (FastAPI, JSON)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Returns `{status, mongo_connected, models_loaded}` |
| GET | `/api/summary` | Total records, median charges, avg charges, smoker share (live from MongoDB) |
| GET | `/api/aggregations/smoker` | Avg charges and count by smoker status |
| GET | `/api/aggregations/region` | Avg charges by region |
| GET | `/api/aggregations/age-group` | Avg BMI and charges by age group |
| GET | `/api/records?limit=20&smoker=&region=` | Paginated sample of records with optional filters (max limit 100) |
| GET | `/api/models/results` | All documents from `model_results`, grouped by task |
| GET | `/api/models/feature-importance` | Random Forest feature importances from the saved model |
| POST | `/api/predict` | Takes user input, returns regression and classification predictions |
| POST | `/api/predictions/log` | Optional: store each prediction in a `predictions` collection |

**Predict request body**
```json
{ "age": 35, "sex": "female", "bmi": 27.5, "children": 2,
  "smoker": "no", "region": "northwest" }
```

**Predict response**
```json
{
  "predicted_charges": 7421.35,
  "model_used": "RandomForestRegressor",
  "cost_class": "Low",
  "class_probability": 0.87,
  "classifier_used": "LogisticRegression",
  "median_charges": 9386.0,
  "compared_to_median_pct": -21,
  "similar_group_avg": 8120.5
}
```

`similar_group_avg` is a live MongoDB query: average charges for records with the same smoker status and a similar age band (±5 years). This makes the prediction page visibly use the database.

**Validation (Pydantic):**
- `age`: integer 18 to 64
- `bmi`: float 15 to 55
- `children`: integer 0 to 5
- `sex`: `male` or `female`
- `smoker`: `yes` or `no`
- `region`: one of `northeast`, `northwest`, `southeast`, `southwest`
- Invalid input returns HTTP 422 with readable field errors, shown next to the form fields.

---

## 7. Predict Page Behavior

- Form fields: age, sex, BMI, children, smoker, region. Labels above fields, flat inputs per `DESIGN_RULES.md`.
- Submit via `fetch` to `/api/predict`, with no page reload. Show a loading state on the button.
- Result area shows:
  1. Predicted annual cost as the largest number on the page.
  2. High or Low cost label with probability.
  3. Comparison to the dataset median ("21% below the median").
  4. Average for similar people (from MongoDB).
  5. A short plain-language note: "Estimate from a student ML model trained on 1,338 records. Not real insurance advice."
- Optional: a "What if?" toggle that re-runs the prediction with `smoker` flipped, to show the effect (this is the strongest demo moment).
- Handle server errors with a clear message and a retry option.

---

## 8. Insights Page

Charts fed by API calls (never hardcoded values):

| Chart | Source | Type |
|---|---|---|
| Average charges: smoker vs non-smoker | `/api/aggregations/smoker` | Bar |
| Average charges by region | `/api/aggregations/region` | Horizontal bar |
| Charges and BMI by age group | `/api/aggregations/age-group` | Bar + line or two small charts |
| Browse records | `/api/records` | Table with smoker and region filter dropdowns and pagination |

Chart rules: flat colors from tokens (accent for the highlighted series, neutrals for the rest), minimal gridlines, direct labels where possible, no gradients, no 3D, no rainbow.

---

## 9. Models Page

- Two tables read from `/api/models/results`:
  - Regression: Model, R², MAE
  - Classification: Model, Accuracy, Precision, Recall, F1
- Best model in each table marked with a plain text label or accent underline, not a badge pile.
- Feature importance bar chart from `/api/models/feature-importance`.
- Short explanation paragraphs of what each metric means in simple words.
- Right-aligned, tabular-figure numbers. Show `trained_at` from `meta.json`.

---

## 10. Backend Implementation Notes

- Create the MongoDB client **once at startup** (FastAPI lifespan), reuse it for all requests.
- Load all model artifacts **once at startup** into memory.
- `predictor.py` steps for one prediction:
  1. Build a one-row DataFrame from the validated input.
  2. Encode `sex` and `smoker` as 0/1 and one-hot `region` exactly as in training (`drop_first=True`); make sure missing dummy columns are added as 0.
  3. Reorder columns using `feature_columns.json`.
  4. Scale `age`, `bmi`, `children` with the saved scaler.
  5. Predict with the best regression model and the best classifier.
- Use `response_model` in routes; return clean JSON, never raw Mongo documents. Always exclude `_id`.
- All MongoDB queries go through functions in `services.py`, which call `src/db_utils.py`.
- Enable CORS only for local origin. Serve static files with FastAPI `StaticFiles`.
- Log errors to console; never expose stack traces or the Mongo URI to the client.
- If MongoDB is unreachable: `/api/predict` still works (model-only) and sets `similar_group_avg` to `null`; data pages show a friendly "database unavailable" message.

---

## 11. Frontend Implementation Notes

- Follow **`DESIGN_RULES.md` strictly**: tokens file first, no gradients/glassmorphism/emoji icons, different layout per section, real content only, 375px mobile check.
- One small `api.js` with a `getJSON(url)` and `postJSON(url, body)` helper that handles errors.
- Show skeleton text or a plain "Loading..." state while charts load; show an error line if a request fails.
- No inline fake numbers. Every statistic on screen comes from an API call or is marked as a placeholder during development.
- Accessible: labeled inputs, visible focus, semantic headings, `aria-live` on the prediction result.

---

## 12. Security and Safety

- Credentials only in `.env`; `.env` listed in `.gitignore`. Never in frontend files.
- The browser never talks to MongoDB, only to the FastAPI endpoints.
- Validate every input server-side. Limit `/api/records` page size.
- Use parameterized dictionary filters only. Never build queries from raw strings or accept raw Mongo operators from the client (whitelist `smoker` and `region` values).
- Prediction disclaimer is visible on the Predict page.

---

## 13. Build Order for the Agent

1. Confirm the ML pipeline from `AGENT_BRIEF.md` runs and fix any gaps; add artifact saving (Section 3).
2. Create `app/` skeleton, `run_server.py`, and `/api/health`.
3. Implement `predictor.py`; test it with 5 hand-made inputs, including a smoker versus non-smoker pair of otherwise identical inputs (the smoker must cost clearly more).
4. Implement the aggregation, records and model-results endpoints using `services.py`.
5. Implement `/api/predict` with validation and the MongoDB `similar_group_avg`.
6. Create `tokens.css` and base layout; build pages one at a time (Home, Predict, Insights, Models, About), screenshotting and self-critiquing each per `DESIGN_RULES.md` Section 11.
7. Wire charts and tables to the API.
8. Test error paths: Mongo stopped, invalid input, missing models.
9. Write the website section of `README.md` (setup, run, screenshots).
10. Final check against the Definition of Done.

---

## 14. Testing

Create `tests/test_api.py` using FastAPI `TestClient` and `pytest` (add `pytest` and `httpx` to requirements):

- `/api/health` returns 200.
- `/api/predict` returns 200 for valid input and 422 for invalid input (age 5, bmi 200, unknown region).
- Smoker prediction is greater than the non-smoker prediction for identical other inputs.
- `/api/aggregations/smoker` returns exactly 2 groups.
- `/api/records?limit=1000` is capped at 100.

---

## 15. Definition of Done

- [ ] `python run_all.py` then `python run_server.py` gives a working site at `http://127.0.0.1:8000`
- [ ] Predict page returns a live regression value and High/Low class, with no page reload
- [ ] Predict result includes a MongoDB-derived "similar people" average
- [ ] Insights page charts and the record table are driven by live MongoDB aggregations
- [ ] Models page shows all 6 metrics from the `model_results` collection plus feature importance
- [ ] No hardcoded statistics anywhere in the frontend
- [ ] Invalid input and database-down cases handled gracefully
- [ ] Credentials only in `.env`; browser never accesses MongoDB directly
- [ ] Design passes the `DESIGN_RULES.md` final self-check, including mobile at 375px
- [ ] Tests pass with `pytest`
- [ ] README updated with run instructions

---

## 16. Optional Extras (only if everything above is done)

- Prediction history page reading from the `predictions` collection
- Download a PDF or CSV of a prediction result
- Compare two people side by side
- Deploy: backend on Render or Railway with MongoDB Atlas (keep a local fallback for the classroom demo)

---

## 17. Final Report to the User (agent's last message)

Reply with: what was built, how to start it, the list of pages and endpoints, a few sample predictions, screenshots taken, assumptions made, and any known limitations.
