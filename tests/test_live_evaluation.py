import pandas as pd
import pytest

from app import server
from src.config import DASHBOARD_COLLECTION, RESULTS_COLLECTION


def test_evaluate_and_persist_dataset_uses_mongodb_and_saves_model_results(monkeypatch):
    dataset = pd.DataFrame(
        [
            {
                "age": 18 + index % 47,
                "sex": "female" if index % 2 else "male",
                "bmi": 18 + index % 20,
                "children": index % 5,
                "smoker": "yes" if index % 2 else "no",
                "region": ("northeast", "northwest", "southeast", "southwest")[
                    index % 4
                ],
                "charges": 1000 + index * 250 + (index % 2) * 10000,
            }
            for index in range(100)
        ]
    )
    collections = {}

    class FakeCollection:
        def __init__(self, name):
            self.name = name
            self.documents = []

        def delete_many(self, _query):
            self.documents.clear()

        def insert_many(self, documents):
            self.documents.extend(documents)

        def insert_one(self, document):
            self.documents.append(document)
            return type("InsertResult", (), {"inserted_id": str(len(self.documents))})()

        def find(self, _query, projection):
            return [
                {key: value for key, value in row.items() if projection.get(key) != 0}
                for row in self.documents
            ]

        def aggregate(self, _pipeline):
            frame = pd.DataFrame(self.documents)
            return [
                {"_id": smoker, "avg_charges": charges}
                for smoker, charges in frame.groupby("smoker")["charges"].mean().items()
            ]

    class FakeDatabase:
        name = "insurance_db"

        def __getitem__(self, name):
            collections.setdefault(name, FakeCollection(name))
            return collections[name]

    class FakeClient:
        def __getitem__(self, _name):
            return FakeDatabase()

        def close(self):
            pass

    monkeypatch.setattr(server, "get_client", FakeClient)

    result = server.evaluate_and_persist_dataset(dataset, "insurance.csv")

    assert result["records"] == 100
    assert result["test_records"] == 20
    assert result["mongo"]["database"] == "insurance_db"
    assert result["mongo"]["dataset_collection"] == DASHBOARD_COLLECTION
    assert len(collections[DASHBOARD_COLLECTION].documents) == 100
    assert len(collections[RESULTS_COLLECTION].documents) == 4
    assert all(
        document["run_id"] == result["run_id"]
        for document in collections[RESULTS_COLLECTION].documents
    )
    assert set(result["regression"]) == {
        "LinearRegression",
        "RandomForestRegressor",
    }
    assert set(result["classification"]) == {
        "LogisticRegression",
        "DecisionTreeClassifier",
    }
    assert result["regression_hyperparameters"] == {
        "LinearRegression": {"fit_intercept": True},
        "RandomForestRegressor": {"n_estimators": 200, "max_depth": 8},
    }
    assert result["classification_hyperparameters"] == {
        "LogisticRegression": {"max_iter": 1000},
        "DecisionTreeClassifier": {"max_depth": 5},
    }
    assert set(result["charts"]) == {
        "actual_vs_predicted",
        "feature_importance",
        "bmi_vs_charges",
        "region_avg_charges",
    }
    assert all(
        image.startswith("data:image/png;base64,")
        for image in result["charts"].values()
    )
    assert {"r2", "mae", "rmse"} <= set(
        result["regression"]["LinearRegression"]
    )
    assert {"accuracy", "precision", "recall", "f1"} <= set(
        result["classification"]["LogisticRegression"]
    )


def test_evaluate_dataset_rejects_csv_missing_required_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        server.evaluate_dataset(pd.DataFrame({"age": [20]}), "incomplete.csv")


def test_evaluate_default_dataset_uses_configured_csv(monkeypatch, tmp_path):
    csv_path = tmp_path / "insurance.csv"
    csv_path.write_text("age,sex\n18,female\n", encoding="utf-8")
    expected_df = pd.DataFrame({"age": [18], "sex": ["female"]})
    expected_result = {"source": "insurance.csv"}
    evaluated = {}

    monkeypatch.setattr(server, "CSV_PATH", str(csv_path))
    monkeypatch.setattr(server.pd, "read_csv", lambda path: expected_df)

    def fake_evaluate_and_persist_dataset(df, source):
        evaluated["df"] = df
        evaluated["source"] = source
        return expected_result

    monkeypatch.setattr(
        server, "evaluate_and_persist_dataset", fake_evaluate_and_persist_dataset
    )

    result = server.evaluate_default_dataset()

    assert result is expected_result
    assert evaluated == {"df": expected_df, "source": "insurance.csv"}


def test_evaluate_default_dataset_reports_missing_csv(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "CSV_PATH", str(tmp_path / "missing.csv"))

    with pytest.raises(FileNotFoundError, match="Upload a CSV"):
        server.evaluate_default_dataset()
