"""
Medical Insurance Cost Prediction Pipeline (MongoDB + PyMongo + ML).
Runs the end-to-end data pipeline from command line:
1. Connects to MongoDB & verifies service
2. Loads insurance.csv into 'policyholders' collection (idempotent)
3. Creates indexes on 'smoker' and 'region'
4. Runs and displays queries and 3 aggregations
5. Demonstrates update_one and delete_one safely
6. Preprocesses data (handles duplicates, encodes, splits, scales with zero leakage)
7. Trains 4 machine learning models (Linear Regression, Random Forest, Logistic Regression, Decision Tree)
8. Evaluates all models (R², MAE, Accuracy, Precision, Recall, F1)
9. Saves results into MongoDB 'model_results' collection
10. Generates 10 charts and exports CSV tables
11. Prints executive summary highlighting top models and top feature
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import MONGO_URI, CSV_PATH, OUTPUT_DIR
from src.db_utils import (
    get_client,
    get_db,
    load_csv_to_mongo,
    create_indexes,
    query_smokers,
    count_by_filter,
    agg_avg_charges_by_smoker,
    agg_avg_charges_by_region,
    agg_by_age_group,
    demo_update_delete,
    fetch_dataframe,
    get_all_results,
)
from src.preprocess import prepare_data
from src.models import train_regression_models, train_classification_models
from src.evaluate import (
    evaluate_regression,
    evaluate_classification,
    build_comparison_tables,
    save_all_evaluations_to_mongo,
    export_results_csv,
    generate_all_charts,
)


def print_header(title: str):
    line = "=" * 70
    print(f"\n{line}\n  {title}\n{line}")


def main():
    print_header("MEDICAL INSURANCE COST PREDICTION: END-TO-END PIPELINE")
    print(f"Target Mongo URI: {MONGO_URI}")
    print(f"Dataset path:     {CSV_PATH}")
    print(f"Outputs path:     {OUTPUT_DIR}")

    # 1. Connect to MongoDB
    print_header("Step 1: MongoDB Connection & Health Check")
    try:
        client = get_client()
        server_info = client.server_info()
        db = get_db(client)
        print(f"Connected to MongoDB version: {server_info.get('version')}")
    except Exception as err:
        print(f"\n[ERROR] MongoDB connection failed:\n{err}", file=sys.stderr)
        print("\nPlease start MongoDB service or update MONGO_URI in .env file.", file=sys.stderr)
        sys.exit(1)

    # 2. Ingest CSV into MongoDB
    print_header("Step 2: CSV Data Ingestion into MongoDB")
    try:
        loaded_count = load_csv_to_mongo(csv_path=CSV_PATH, drop_existing=True, db=db)
        print(f"Successfully loaded {loaded_count} policyholder records into 'policyholders'.")
        assert loaded_count == 1338, f"Expected 1,338 records, got {loaded_count}"
    except Exception as err:
        print(f"\n[ERROR] Ingestion failed:\n{err}", file=sys.stderr)
        sys.exit(1)

    # 3. Create Indexes
    print_header("Step 3: Index Creation")
    indices = create_indexes(db=db)
    print(f"Indexes created: {indices}")

    # 4. Demonstrate Queries & Aggregations
    print_header("Step 4: MongoDB Queries & Aggregations")
    smokers_count = query_smokers(db=db)
    non_smokers_count = count_by_filter({"smoker": "no"}, db=db)
    parents_3plus = count_by_filter({"children": {"$gte": 3}}, db=db)
    print(f"Query 1: Smokers count:              {smokers_count} ({smokers_count/loaded_count*100:.1f}%)")
    print(f"Query 2: Non-Smokers count:          {non_smokers_count} ({non_smokers_count/loaded_count*100:.1f}%)")
    print(f"Query 3: Policyholders w/ >=3 kids:  {parents_3plus}")

    print("\nAggregation 1 (Average Charges by Smoker Status):")
    smoker_agg = agg_avg_charges_by_smoker(db=db)
    for row in smoker_agg:
        status = "Smoker" if row["_id"] == "yes" else "Non-Smoker"
        print(f"  {status:12}: Mean Charges = ${row['avg_charges']:,.2f} (n={row['count']})")

    print("\nAggregation 2 (Average Charges by Region - sorted desc):")
    region_agg = agg_avg_charges_by_region(db=db)
    for row in region_agg:
        print(f"  {row['_id']:12}: Mean Charges = ${row['avg_charges']:,.2f} (n={row['count']})")

    print("\nAggregation 3 (Age Bracket Bucket Aggregation):")
    age_agg = agg_by_age_group(db=db)
    for row in age_agg:
        print(f"  Age {row['_id']:<5}: Mean BMI = {row['avg_bmi']:.2f}, Mean Charges = ${row['avg_charges']:,.2f} (n={row['count']})")

    # 5. Demo update and delete safely
    print_header("Step 5: Safe Demo of update_one and delete_one")
    demo_res = demo_update_delete(db=db)
    print(f"Demo dummy document created and modified: {demo_res['modified_count']} doc(s) updated.")
    print(f"Demo dummy document deleted:              {demo_res['deleted_count']} doc(s) removed.")
    print(f"Clean removal verified:                   {demo_res['clean_removal_verified']}")
    verified_count = count_by_filter({}, db=db)
    print(f"Original dataset intact count:            {verified_count} documents.")

    # 6. Data Preprocessing
    print_header("Step 6: Data Preprocessing & Validation (From MongoDB)")
    data = prepare_data(db=db)
    q_rep = data["quality_report"]
    print(f"Raw documents ingested:   {q_rep['initial_rows']}")
    print(f"Duplicates removed:       {q_rep['duplicates_removed']}")
    print(f"Cleaned dataset size:     {q_rep['cleaned_rows']}")
    print(f"Missing values found:     {q_rep['has_missing']}")
    print(f"Charges median threshold: ${data['median_charges']:,.2f}")
    print(f"Engineered features ({len(data['feature_names'])}): {data['feature_names']}")
    print(f"Regression Train/Test:    {data['X_train_reg'].shape[0]} / {data['X_test_reg'].shape[0]}")
    print(f"Classification Train/Test:{data['X_train_clf'].shape[0]} / {data['X_test_clf'].shape[0]}")

    # 7. Model Training
    print_header("Step 7: Machine Learning Model Training")
    print("Training Regression models (LinearRegression, RandomForestRegressor)...")
    models_reg = train_regression_models(data)
    print("Training Classification models (LogisticRegression, DecisionTreeClassifier)...")
    models_clf = train_classification_models(data)
    print("All 4 models successfully trained.")

    # 8. Evaluation
    print_header("Step 8: Model Evaluation & Metric Calculation")
    X_test_reg = data.get("X_test_reg", data["X_test"])
    y_test_reg = data["y_reg_test"]
    X_test_clf = data.get("X_test_clf", data["X_test"])
    y_test_clf = data["y_clf_test"]

    reg_evals = {}
    for name, model in models_reg.items():
        metrics = evaluate_regression(model, X_test_reg, y_test_reg)
        params = {k: v for k, v in model.get_params().items() if isinstance(v, (int, float, str, bool))}
        reg_evals[name] = {
            "model_name": name,
            "task": "regression",
            "metrics": metrics,
            "params": params,
            "train_rows": len(data["X_train_reg"]),
            "test_rows": len(data["X_test_reg"]),
        }

    clf_evals = {}
    for name, model in models_clf.items():
        metrics = evaluate_classification(model, X_test_clf, y_test_clf)
        params = {k: v for k, v in model.get_params().items() if isinstance(v, (int, float, str, bool))}
        clf_evals[name] = {
            "model_name": name,
            "task": "classification",
            "metrics": metrics,
            "params": params,
            "train_rows": len(data["X_train_clf"]),
            "test_rows": len(data["X_test_clf"]),
        }

    df_reg, df_clf = build_comparison_tables(reg_evals, clf_evals)

    print("\n--- REGRESSION METRICS TABLE ---")
    print(df_reg.to_string(index=False))

    print("\n--- CLASSIFICATION METRICS TABLE ---")
    print(df_clf.to_string(index=False))

    # 9. Save to MongoDB
    print_header("Step 9: Persisting Results into MongoDB (model_results)")
    all_eval_docs = list(reg_evals.values()) + list(clf_evals.values())
    saved_ids = save_all_evaluations_to_mongo(all_eval_docs, db=db)
    print(f"Saved {len(saved_ids)} evaluation documents to 'model_results' collection.")
    df_db_results = get_all_results(db=db)
    print(f"Total documents in 'model_results': {len(df_db_results)}")

    # 10. Save Charts & Export CSVs
    print_header("Step 10: Generating Publication Charts and Exporting CSVs")
    reg_csv, clf_csv = export_results_csv(df_reg, df_clf)
    print(f"Exported regression results:     {reg_csv}")
    print(f"Exported classification results: {clf_csv}")

    charts = generate_all_charts(
        df_clean=data["df_clean"],
        df_encoded=data["df_encoded"],
        region_agg_data=region_agg,
        models_reg=models_reg,
        models_clf=models_clf,
        data=data,
        df_reg_metrics=df_reg,
        df_clf_metrics=df_clf,
    )
    print(f"Generated {len(charts)} publication-quality charts in '{OUTPUT_DIR}':")
    for cp in charts:
        print(f"  [OK] {Path(cp).name}")

    # 11. Final Summary
    print_header("PROJECT EXECUTIVE SUMMARY")
    best_reg = df_reg.iloc[0]
    best_clf = df_clf.iloc[0]

    rf_model = models_reg["RandomForestRegressor"]
    features = data["feature_names"]
    importances = rf_model.feature_importances_
    top_feature_idx = importances.argmax()
    top_feature = features[top_feature_idx]
    top_feature_pct = importances[top_feature_idx] * 100

    print(f"* Best Regression Model:     {best_reg['Model']} (R2 = {best_reg['R2 Score']:.4f}, MAE = ${best_reg['MAE ($)']:,.2f})")
    print(f"* Best Classification Model: {best_clf['Model']} (F1 = {best_clf['F1 Score']:.4f}, Accuracy = {best_clf['Accuracy']*100:.2f}%)")
    print(f"* Dominant Predictive Factor: '{top_feature}' ({top_feature_pct:.1f}% relative importance)")
    print(f"* Smoker Cost Disparity:     Smokers pay ~3.8x higher mean charges (${smoker_agg[0]['avg_charges']:,.2f} vs ${smoker_agg[1]['avg_charges']:,.2f})")
    print(f"* All artifacts generated successfully in '{OUTPUT_DIR}/'.")
    print("=" * 70)


if __name__ == "__main__":
    main()
