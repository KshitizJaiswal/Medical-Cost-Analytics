"""Small standard-library web server for live insurance-model evaluation."""

import base64
import json
import mimetypes
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from pymongo.errors import PyMongoError

from src.config import (
    BASE_DIR,
    CSV_PATH,
    DASHBOARD_COLLECTION,
    DB_NAME,
    PALETTE,
    RESULTS_COLLECTION,
)
from src.db_utils import get_client, save_model_result
from src.evaluate import evaluate_classification, evaluate_regression
from src.models import train_classification_models, train_regression_models
from src.preprocess import prepare_data


MAX_UPLOAD_BYTES = 5 * 1024 * 1024
REQUIRED_COLUMNS = {
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region",
    "charges",
}


def evaluate_dataset(df: pd.DataFrame, source: str) -> dict:
    """Train and evaluate the project's models against a supplied CSV dataset."""
    clean_df = _clean_dataset(df)
    return _calculate_metrics(clean_df, source)


def _clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    missing_columns = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_columns:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(missing_columns)
        )

    column_order = [
        "age",
        "sex",
        "bmi",
        "children",
        "smoker",
        "region",
        "charges",
    ]
    clean_df = df[column_order].copy()
    for column in ("sex", "smoker", "region"):
        clean_df[column] = clean_df[column].astype("string").str.strip().str.lower()

    for column in ("age", "bmi", "children", "charges"):
        clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")

    if clean_df.isna().any().any():
        raise ValueError("CSV contains blank or invalid values in required columns.")
    if not np.isfinite(clean_df[["age", "bmi", "children", "charges"]]).all().all():
        raise ValueError("Numeric columns must contain only finite values.")
    if not clean_df["sex"].isin(["female", "male"]).all():
        raise ValueError("The sex column must contain only 'female' or 'male'.")
    if not clean_df["smoker"].isin(["yes", "no"]).all():
        raise ValueError("The smoker column must contain only 'yes' or 'no'.")
    if set(clean_df["smoker"]) != {"yes", "no"}:
        raise ValueError("Dataset must include both smokers and non-smokers.")
    if not clean_df["region"].isin(
        ["northeast", "northwest", "southeast", "southwest"]
    ).all():
        raise ValueError(
            "The region column must contain northeast, northwest, southeast, or southwest."
        )

    clean_df = clean_df.drop_duplicates().reset_index(drop=True)
    if len(clean_df) < 10:
        raise ValueError("At least 10 unique valid rows are required to evaluate models.")
    high_cost = clean_df["charges"] > clean_df["charges"].median()
    if high_cost.nunique() != 2 or high_cost.value_counts().min() < 2:
        raise ValueError(
            "The charges column must contain enough variation to create both cost classes."
        )
    return clean_df


def _figure_data_uri(figure: Figure) -> str:
    image = BytesIO()
    FigureCanvasAgg(figure).print_png(image)
    return "data:image/png;base64," + base64.b64encode(image.getvalue()).decode("ascii")


def _generate_dashboard_charts(
    clean_df: pd.DataFrame,
    data: dict,
    regression_models: dict,
) -> dict:
    charts = {}
    forest = regression_models["RandomForestRegressor"]

    figure = Figure(figsize=(7, 4.5), layout="constrained")
    axes = figure.subplots()
    predictions = forest.predict(data["X_test_reg"])
    actual = data["y_reg_test"]
    axes.scatter(actual, predictions, color=PALETTE["accent"], alpha=0.65, s=22)
    plot_min = min(float(actual.min()), float(predictions.min()))
    plot_max = max(float(actual.max()), float(predictions.max()))
    axes.plot(
        [plot_min, plot_max],
        [plot_min, plot_max],
        color=PALETTE["neutral_dark"],
        linestyle="--",
        linewidth=1.5,
    )
    axes.set(title="Actual vs Predicted Charges", xlabel="Actual Charges ($)", ylabel="Predicted Charges ($)")
    charts["actual_vs_predicted"] = _figure_data_uri(figure)
    figure.clear()

    figure = Figure(figsize=(7, 4.5), layout="constrained")
    axes = figure.subplots()
    feature_names = data["feature_names"]
    importance_order = np.argsort(forest.feature_importances_)
    axes.barh(
        [feature_names[index] for index in importance_order],
        forest.feature_importances_[importance_order],
        color=PALETTE["accent"],
    )
    axes.set(title="Random Forest Feature Importance", xlabel="Importance", ylabel="Feature")
    charts["feature_importance"] = _figure_data_uri(figure)
    figure.clear()

    figure = Figure(figsize=(7, 4.5), layout="constrained")
    axes = figure.subplots()
    smoker_colors = {"no": PALETTE["muted"], "yes": PALETTE["accent"]}
    for smoker_status, color in smoker_colors.items():
        group = clean_df[clean_df["smoker"] == smoker_status]
        axes.scatter(
            group["bmi"],
            group["charges"],
            label="Smoker" if smoker_status == "yes" else "Non-smoker",
            color=color,
            alpha=0.65,
            s=22,
        )
    axes.set(title="BMI vs Charges by Smoker Status", xlabel="BMI", ylabel="Charges ($)")
    axes.legend(frameon=False)
    charts["bmi_vs_charges"] = _figure_data_uri(figure)
    figure.clear()

    figure = Figure(figsize=(7, 4.5), layout="constrained")
    axes = figure.subplots()
    region_means = clean_df.groupby("region")["charges"].mean().sort_values()
    region_colors = [
        PALETTE["accent"] if region == region_means.idxmax() else PALETTE["neutral_dark"]
        for region in region_means.index
    ]
    axes.bar(region_means.index, region_means.values, color=region_colors)
    axes.set(title="Average Charges by Region", xlabel="Region", ylabel="Average Charges ($)")
    axes.tick_params(axis="x", rotation=20)
    charts["region_avg_charges"] = _figure_data_uri(figure)

    return charts


def _calculate_metrics(clean_df: pd.DataFrame, source: str) -> dict:
    data = prepare_data(df=clean_df)
    regression_models = train_regression_models(data)
    classification_models = train_classification_models(data)

    def key_hyperparameters(models: dict, selected_parameters: dict) -> dict:
        return {
            name: {
                parameter: model.get_params()[parameter]
                for parameter in selected_parameters[name]
            }
            for name, model in models.items()
        }

    regression = {
        name: evaluate_regression(
            model, data["X_test_reg"], data["y_reg_test"]
        )
        for name, model in regression_models.items()
    }
    classification = {
        name: evaluate_classification(
            model, data["X_test_clf"], data["y_clf_test"]
        )
        for name, model in classification_models.items()
    }

    return {
        "source": source,
        "records": len(clean_df),
        "test_records": len(data["X_test_reg"]),
        "median_charges": round(data["median_charges"], 2),
        "smoker_mean_charges": round(
            float(clean_df.loc[clean_df["smoker"] == "yes", "charges"].mean()), 2
        ),
        "non_smoker_mean_charges": round(
            float(clean_df.loc[clean_df["smoker"] == "no", "charges"].mean()), 2
        ),
        "regression": regression,
        "classification": classification,
        "regression_hyperparameters": key_hyperparameters(
            regression_models,
            {
                "LinearRegression": ("fit_intercept",),
                "RandomForestRegressor": ("n_estimators", "max_depth"),
            },
        ),
        "classification_hyperparameters": key_hyperparameters(
            classification_models,
            {
                "LogisticRegression": ("max_iter",),
                "DecisionTreeClassifier": ("max_depth",),
            },
        ),
        "charts": _generate_dashboard_charts(clean_df, data, regression_models),
    }


def evaluate_and_persist_dataset(df: pd.DataFrame, source: str) -> dict:
    """Persist the active dashboard dataset, evaluate it from MongoDB, and save results."""
    clean_df = _clean_dataset(df)
    client = get_client()
    try:
        db = client[DB_NAME]
        dataset_collection = db[DASHBOARD_COLLECTION]
        dataset_collection.delete_many({})
        dataset_collection.insert_many(clean_df.to_dict(orient="records"))

        mongo_df = pd.DataFrame(
            list(dataset_collection.find({}, {"_id": 0}))
        )
        if mongo_df.empty:
            raise RuntimeError("MongoDB returned no records for the saved dashboard dataset.")

        result = _calculate_metrics(mongo_df, source)
        run_id = str(uuid4())
        common_metadata = {
            "run_id": run_id,
            "source": source,
            "dataset_rows": result["records"],
            "train_rows": result["records"] - result["test_records"],
            "test_rows": result["test_records"],
        }

        for model_name, metrics in result["regression"].items():
            save_model_result(
                {
                    **common_metadata,
                    "model_name": model_name,
                    "task": "regression",
                    "metrics": metrics,
                },
                db=db,
            )
        for model_name, metrics in result["classification"].items():
            save_model_result(
                {
                    **common_metadata,
                    "model_name": model_name,
                    "task": "classification",
                    "metrics": metrics,
                },
                db=db,
            )

        smoker_means = {
            item["_id"]: item["avg_charges"]
            for item in dataset_collection.aggregate(
                [
                    {
                        "$group": {
                            "_id": "$smoker",
                            "avg_charges": {"$avg": "$charges"},
                        }
                    }
                ]
            )
        }
        result["smoker_mean_charges"] = round(float(smoker_means["yes"]), 2)
        result["non_smoker_mean_charges"] = round(float(smoker_means["no"]), 2)
        result["run_id"] = run_id
        result["mongo"] = {
            "database": db.name,
            "dataset_collection": dataset_collection.name,
            "results_collection": RESULTS_COLLECTION,
        }
        return result
    finally:
        client.close()


def evaluate_default_dataset() -> dict:
    """Evaluate the bundled dataset used by the dashboard when no CSV is uploaded."""
    path = Path(CSV_PATH)
    if not path.is_file():
        raise FileNotFoundError(
            f"Default dataset not found at '{path}'. Upload a CSV to run an evaluation."
        )
    return evaluate_and_persist_dataset(pd.read_csv(path), path.name)


class ProjectHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        request_path = urlsplit(self.path).path
        if request_path == "/api/benchmark":
            try:
                self._send_json(evaluate_default_dataset())
            except (ValueError, FileNotFoundError, pd.errors.ParserError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            except (ConnectionError, PyMongoError):
                traceback.print_exc()
                self._send_json(
                    {
                        "error": "MongoDB is unavailable. Start MongoDB or check MONGO_URI in .env."
                    },
                    status=503,
                )
            except Exception:
                traceback.print_exc()
                self._send_json(
                    {"error": "Model evaluation failed. Check the server log."},
                    status=500,
                )
            return

        relative = "index.html" if request_path == "/" else unquote(request_path).lstrip("/")
        if relative not in {"index.html"} and not relative.startswith(
            ("styles/", "outputs/")
        ):
            self.send_error(404)
            return

        target = (BASE_DIR / relative).resolve()
        try:
            target.relative_to(BASE_DIR.resolve())
        except ValueError:
            self.send_error(404)
            return
        if not target.is_file() or target.suffix.lower() not in {
            ".html",
            ".css",
            ".png",
        }:
            self.send_error(404)
            return

        body = target.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/benchmark":
            self.send_error(404)
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"error": "Invalid request length."}, status=400)
            return
        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
            self._send_json(
                {"error": "Upload must be a non-empty CSV smaller than 5 MB."},
                status=413,
            )
            return

        try:
            request_data = json.loads(self.rfile.read(content_length))
            if not isinstance(request_data, dict):
                raise ValueError("Request body must be a JSON object.")
            csv_text = request_data.get("csv")
            source = request_data.get("filename", "uploaded.csv")
            if not isinstance(csv_text, str):
                raise ValueError("Upload must contain CSV text.")
            if not isinstance(source, str) or not source.strip():
                raise ValueError("Upload filename must be a non-empty string.")
            result = evaluate_and_persist_dataset(
                pd.read_csv(StringIO(csv_text)), Path(source).name
            )
        except (ValueError, pd.errors.ParserError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, status=400)
        except (ConnectionError, PyMongoError):
            traceback.print_exc()
            self._send_json(
                {
                    "error": "MongoDB is unavailable. Start MongoDB or check MONGO_URI in .env."
                },
                status=503,
            )
        except Exception:
            traceback.print_exc()
            self._send_json({"error": "Model evaluation failed. Check the server log."}, status=500)
        else:
            self._send_json(result)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), ProjectHandler)
    print("Live model dashboard: http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping live model dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
