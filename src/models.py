"""
Machine learning model definitions and training routines.
Implements Linear Regression, Random Forest Regressor,
Logistic Regression, and Decision Tree Classifier.
"""

from typing import Any, Dict

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE


def build_regression_models() -> Dict[str, Any]:
    """Instantiate regression models."""
    return {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def build_classification_models() -> Dict[str, Any]:
    """Instantiate classification models."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(
            max_depth=5,
            random_state=RANDOM_STATE,
        ),
    }


def train_regression_models(data: Dict[str, Any]) -> Dict[str, Any]:
    """Train regression models on the preprocessed training dataset."""
    X_train = data.get("X_train_reg", data["X_train"])
    y_train = data["y_reg_train"]

    fitted_models = {}
    for name, model in build_regression_models().items():
        model.fit(X_train, y_train)
        fitted_models[name] = model

    return fitted_models


def train_classification_models(data: Dict[str, Any]) -> Dict[str, Any]:
    """Train classification models on the preprocessed training dataset."""
    X_train = data.get("X_train_clf", data["X_train"])
    y_train = data["y_clf_train"]

    fitted_models = {}
    for name, model in build_classification_models().items():
        model.fit(X_train, y_train)
        fitted_models[name] = model

    return fitted_models

