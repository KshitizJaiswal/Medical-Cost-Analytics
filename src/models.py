"""
Machine learning model definitions and training routines.
Implements Linear Regression, Random Forest Regressor,
Logistic Regression, and Decision Tree Classifier with strict reproducibility.
"""

from typing import Any, Dict, Optional

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

from src.config import RANDOM_STATE


def build_regression_models() -> Dict[str, Any]:
    """
    Instantiate regression model architectures as specified in architecture.md:
    - LinearRegression with default parameters.
    - RandomForestRegressor with n_estimators=200, max_depth=8, random_state=42.
    """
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
    """
    Instantiate classification model architectures as specified in architecture.md:
    - LogisticRegression with max_iter=1000, random_state=42.
    - DecisionTreeClassifier with max_depth=5, random_state=42.
    """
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


def train_regression_models(
    data: Dict[str, Any],
    tune: bool = False,
) -> Dict[str, Any]:
    """
    Train regression models on the preprocessed training dataset.
    
    Uses 'X_train_reg' and 'y_reg_train' from data dict.
    If tune=True, optionally performs GridSearchCV on RandomForestRegressor.
    Returns dictionary of fitted models.
    """
    X_train = data.get("X_train_reg", data["X_train"])
    y_train = data["y_reg_train"]

    models = build_regression_models()
    fitted_models = {}

    for name, model in models.items():
        if tune and name == "RandomForestRegressor":
            param_grid = {
                "n_estimators": [100, 200],
                "max_depth": [6, 8, 10],
                "min_samples_split": [2, 5],
            }
            grid = GridSearchCV(
                model, param_grid, cv=5, scoring="r2", n_jobs=-1
            )
            grid.fit(X_train, y_train)
            fitted_models[name] = grid.best_estimator_
            fitted_models[f"{name}_grid"] = grid
        else:
            model.fit(X_train, y_train)
            fitted_models[name] = model

    return fitted_models


def train_classification_models(
    data: Dict[str, Any],
    tune: bool = False,
) -> Dict[str, Any]:
    """
    Train classification models on the preprocessed training dataset.
    
    Uses 'X_train_clf' and 'y_clf_train' from data dict.
    If tune=True, optionally performs GridSearchCV on DecisionTreeClassifier.
    Returns dictionary of fitted models.
    """
    X_train = data.get("X_train_clf", data["X_train"])
    y_train = data["y_clf_train"]

    models = build_classification_models()
    fitted_models = {}

    for name, model in models.items():
        if tune and name == "DecisionTreeClassifier":
            param_grid = {
                "max_depth": [3, 5, 7],
                "min_samples_split": [2, 5, 10],
                "criterion": ["gini", "entropy"],
            }
            grid = GridSearchCV(
                model, param_grid, cv=5, scoring="f1", n_jobs=-1
            )
            grid.fit(X_train, y_train)
            fitted_models[name] = grid.best_estimator_
            fitted_models[f"{name}_grid"] = grid
        else:
            model.fit(X_train, y_train)
            fitted_models[name] = model

    return fitted_models

