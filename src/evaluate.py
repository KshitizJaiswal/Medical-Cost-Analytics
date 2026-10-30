"""
Evaluation and visualization module for Medical Insurance Cost Prediction.
Computes regression (R², MAE, RMSE) and classification (Accuracy, Precision,
Recall, F1, Confusion Matrix) metrics. Saves results to MongoDB and outputs/
directory, and produces charts following design_rules.md aesthetics.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from src.config import OUTPUT_DIR, PALETTE
from src.db_utils import get_db, save_model_result


def set_design_style():
    """
    Configure matplotlib aesthetic parameters to adhere strictly to design_rules.md:
    Warm palette, subtle lines, no gradients, high legibility.
    """
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["surface"],
            "axes.edgecolor": PALETTE["line"],
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "grid.color": PALETTE["line"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "text.color": PALETTE["text"],
            "axes.labelcolor": PALETTE["text"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Helvetica Neue", "Arial"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "figure.dpi": 150,
        }
    )


def evaluate_regression(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, float]:
    """
    Evaluate regression model with R², MAE, and RMSE.
    """
    y_pred = model.predict(X_test)
    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    return {
        "r2": round(r2, 4),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
    }


def evaluate_classification(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """
    Evaluate classification model with Accuracy, Precision, Recall, F1,
    and Confusion Matrix (positive class = 1 / high cost).
    """
    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": cm,
    }


def build_comparison_tables(
    reg_evals: Dict[str, Dict[str, Any]],
    clf_evals: Dict[str, Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build clean tabular summary DataFrames for regression and classification results.
    """
    reg_rows = []
    for name, ev in reg_evals.items():
        reg_rows.append(
            {
                "Model": name,
                "R2 Score": ev["metrics"]["r2"],
                "MAE ($)": ev["metrics"]["mae"],
                "RMSE ($)": ev["metrics"]["rmse"],
            }
        )
    df_reg = pd.DataFrame(reg_rows).sort_values(by="R2 Score", ascending=False).reset_index(drop=True)

    clf_rows = []
    for name, ev in clf_evals.items():
        clf_rows.append(
            {
                "Model": name,
                "Accuracy": ev["metrics"]["accuracy"],
                "Precision": ev["metrics"]["precision"],
                "Recall": ev["metrics"]["recall"],
                "F1 Score": ev["metrics"]["f1"],
            }
        )
    df_clf = pd.DataFrame(clf_rows).sort_values(by="F1 Score", ascending=False).reset_index(drop=True)

    return df_reg, df_clf


def save_all_evaluations_to_mongo(
    evaluations: List[Dict[str, Any]],
    db: Any = None,
) -> List[str]:
    """
    Save all model evaluation documents into MongoDB results collection.
    """
    database = db if db is not None else get_db()
    saved_ids = []
    for item in evaluations:
        res_id = save_model_result(item, db=database)
        saved_ids.append(res_id)
    return saved_ids


def export_results_csv(
    df_reg: pd.DataFrame,
    df_clf: pd.DataFrame,
    output_dir: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Save evaluation tables to CSV files in outputs/ directory.
    """
    out_path = Path(output_dir or OUTPUT_DIR)
    out_path.mkdir(parents=True, exist_ok=True)

    reg_path = out_path / "regression_results.csv"
    clf_path = out_path / "classification_results.csv"

    df_reg.to_csv(reg_path, index=False)
    df_clf.to_csv(clf_path, index=False)

    return str(reg_path), str(clf_path)


def generate_all_charts(
    df_clean: pd.DataFrame,
    df_encoded: pd.DataFrame,
    region_agg_data: List[Dict[str, Any]],
    models_reg: Dict[str, Any],
    models_clf: Dict[str, Any],
    data: Dict[str, Any],
    df_reg_metrics: pd.DataFrame,
    df_clf_metrics: pd.DataFrame,
    output_dir: Optional[str] = None,
) -> List[str]:
    """
    Generate and save all 10 project charts with restrained, publication-grade styling.
    Saved at 150 DPI into outputs/.
    """
    set_design_style()
    out_path = Path(output_dir or OUTPUT_DIR)
    out_path.mkdir(parents=True, exist_ok=True)
    created_charts = []

    # -------------------------------------------------------------
    # Chart 01: Charges Distribution
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    median_val = float(df_clean["charges"].median())
    mean_val = float(df_clean["charges"].mean())

    ax.hist(
        df_clean["charges"],
        bins=35,
        color=PALETTE["neutral_dark"],
        edgecolor=PALETTE["surface"],
        alpha=0.85,
    )
    ax.axvline(
        median_val,
        color=PALETTE["accent"],
        linestyle="--",
        linewidth=1.8,
        label=f"Median: ${median_val:,.0f}",
    )
    ax.axvline(
        mean_val,
        color=PALETTE["muted"],
        linestyle=":",
        linewidth=1.6,
        label=f"Mean: ${mean_val:,.0f}",
    )
    ax.set_title("Distribution of Medical Charges", loc="left", pad=12)
    ax.set_xlabel("Charges ($)")
    ax.set_ylabel("Number of Policyholders")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["line"])
    p01 = str(out_path / "01_charges_distribution.png")
    fig.tight_layout()
    fig.savefig(p01, dpi=150)
    plt.close(fig)
    created_charts.append(p01)

    # -------------------------------------------------------------
    # Chart 02: Smoker vs Charges
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4.5))
    palette_smoker = {"no": PALETTE["muted"], "yes": PALETTE["accent"]}
    sns.boxplot(
        x="smoker",
        y="charges",
        data=df_clean,
        hue="smoker",
        palette=palette_smoker,
        legend=False,
        width=0.45,
        ax=ax,
        fliersize=3,
    )
    ax.set_title("Medical Charges by Smoker Status", loc="left", pad=12)
    ax.set_xlabel("Smoker Status")
    ax.set_ylabel("Charges ($)")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non-Smoker", "Smoker"])
    ax.spines[["top", "right"]].set_visible(False)
    p02 = str(out_path / "02_smoker_vs_charges.png")
    fig.tight_layout()
    fig.savefig(p02, dpi=150)
    plt.close(fig)
    created_charts.append(p02)

    # -------------------------------------------------------------
    # Chart 03: Age vs Charges
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for smoker_val, color, lbl in [
        ("no", PALETTE["muted"], "Non-Smoker"),
        ("yes", PALETTE["accent"], "Smoker"),
    ]:
        sub = df_clean[df_clean["smoker"] == smoker_val]
        ax.scatter(
            sub["age"],
            sub["charges"],
            c=color,
            alpha=0.65,
            edgecolors="none",
            s=36,
            label=lbl,
        )
    ax.set_title("Age vs Charges Colored by Smoker Status", loc="left", pad=12)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Charges ($)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["line"])
    p03 = str(out_path / "03_age_vs_charges.png")
    fig.tight_layout()
    fig.savefig(p03, dpi=150)
    plt.close(fig)
    created_charts.append(p03)

    # -------------------------------------------------------------
    # Chart 04: BMI vs Charges
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for smoker_val, color, lbl in [
        ("no", PALETTE["muted"], "Non-Smoker"),
        ("yes", PALETTE["accent"], "Smoker"),
    ]:
        sub = df_clean[df_clean["smoker"] == smoker_val]
        ax.scatter(
            sub["bmi"],
            sub["charges"],
            c=color,
            alpha=0.65,
            edgecolors="none",
            s=36,
            label=lbl,
        )
    ax.axvline(
        30,
        color=PALETTE["text"],
        linestyle=":",
        linewidth=1.2,
        label="Obese Threshold (BMI >= 30)",
    )
    ax.set_title("BMI vs Charges Highlighting Smoker Interaction", loc="left", pad=12)
    ax.set_xlabel("BMI (Body Mass Index)")
    ax.set_ylabel("Charges ($)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["line"])
    p04 = str(out_path / "04_bmi_vs_charges.png")
    fig.tight_layout()
    fig.savefig(p04, dpi=150)
    plt.close(fig)
    created_charts.append(p04)

    # -------------------------------------------------------------
    # Chart 05: Region Average Charges (from MongoDB Aggregation)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    df_region = pd.DataFrame(region_agg_data)
    regions = df_region["_id"].tolist()
    avg_charges = df_region["avg_charges"].tolist()
    # Highlight max region with accent
    max_charge = max(avg_charges)
    bar_colors = [
        PALETTE["accent"] if c == max_charge else PALETTE["neutral_dark"]
        for c in avg_charges
    ]

    bars = ax.bar(regions, avg_charges, color=bar_colors, width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 200,
            f"${h:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=PALETTE["text"],
        )
    ax.set_title("Average Medical Charges by Region (MongoDB Aggregation)", loc="left", pad=12)
    ax.set_xlabel("Geographic Region")
    ax.set_ylabel("Mean Charges ($)")
    ax.set_ylim(0, max_charge * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    p05 = str(out_path / "05_region_avg_charges.png")
    fig.tight_layout()
    fig.savefig(p05, dpi=150)
    plt.close(fig)
    created_charts.append(p05)

    # -------------------------------------------------------------
    # Chart 06: Correlation Heatmap
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr = df_encoded.corr()
    cmap = sns.diverging_palette(220, 15, as_cmap=True)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0,
        linewidths=0.5,
        linecolor=PALETTE["line"],
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", loc="left", pad=12)
    p06 = str(out_path / "06_correlation_heatmap.png")
    fig.tight_layout()
    fig.savefig(p06, dpi=150)
    plt.close(fig)
    created_charts.append(p06)

    # -------------------------------------------------------------
    # Chart 07: Actual vs Predicted (Best Regression Model)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    best_reg_name = df_reg_metrics.iloc[0]["Model"]
    best_reg_model = models_reg[best_reg_name]
    X_test_reg = data.get("X_test_reg", data["X_test"])
    y_test_reg = data["y_reg_test"]
    y_pred_reg = best_reg_model.predict(X_test_reg)

    ax.scatter(
        y_test_reg,
        y_pred_reg,
        color=PALETTE["neutral_dark"],
        alpha=0.6,
        s=32,
        label="Test Observations",
    )
    min_pt = min(y_test_reg.min(), y_pred_reg.min())
    max_pt = max(y_test_reg.max(), y_pred_reg.max())
    ax.plot(
        [min_pt, max_pt],
        [min_pt, max_pt],
        color=PALETTE["accent"],
        linestyle="--",
        linewidth=1.8,
        label="Ideal Fit (y = x)",
    )
    ax.set_title(
        f"Actual vs Predicted Charges ({best_reg_name})", loc="left", pad=12
    )
    ax.set_xlabel("Actual Charges ($)")
    ax.set_ylabel("Predicted Charges ($)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["line"])
    p07 = str(out_path / "07_actual_vs_predicted.png")
    fig.tight_layout()
    fig.savefig(p07, dpi=150)
    plt.close(fig)
    created_charts.append(p07)

    # -------------------------------------------------------------
    # Chart 08: Confusion Matrices for Classifiers
    # -------------------------------------------------------------
    X_test_clf = data.get("X_test_clf", data["X_test"])
    y_test_clf = data["y_clf_test"]

    for clf_name, clf_model in models_clf.items():
        if clf_name.endswith("_grid"):
            continue
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        y_pred = clf_model.predict(X_test_clf)
        cm = confusion_matrix(y_test_clf, y_pred)

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Low Cost (0)", "High Cost (1)"],
            yticklabels=["Low Cost (0)", "High Cost (1)"],
            linewidths=1,
            linecolor=PALETTE["line"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix: {clf_name}", loc="left", pad=12)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        p08 = str(out_path / f"08_confusion_matrix_{clf_name}.png")
        fig.tight_layout()
        fig.savefig(p08, dpi=150)
        plt.close(fig)
        created_charts.append(p08)

    # -------------------------------------------------------------
    # Chart 09: Feature Importance (Random Forest Regressor)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rf_model = models_reg.get("RandomForestRegressor")
    if rf_model is not None:
        importances = rf_model.feature_importances_
        features = data["feature_names"]
        df_feat = pd.DataFrame({"Feature": features, "Importance": importances})
        df_feat = df_feat.sort_values(by="Importance", ascending=True)

        bar_colors = [
            PALETTE["accent"] if i == len(df_feat) - 1 else PALETTE["muted"]
            for i in range(len(df_feat))
        ]
        bars = ax.barh(df_feat["Feature"], df_feat["Importance"], color=bar_colors, height=0.55)
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.01,
                bar.get_y() + bar.get_height() / 2.0,
                f"{w:.3f}",
                va="center",
                fontsize=9,
                color=PALETTE["text"],
            )
        ax.set_title("Random Forest Feature Importances", loc="left", pad=12)
        ax.set_xlabel("Relative Importance")
        ax.set_xlim(0, max(importances) * 1.15)
        ax.spines[["top", "right"]].set_visible(False)
        p09 = str(out_path / "09_feature_importance.png")
        fig.tight_layout()
        fig.savefig(p09, dpi=150)
        plt.close(fig)
        created_charts.append(p09)

    # -------------------------------------------------------------
    # Chart 10: Model Comparison
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Regression R2 comparison
    reg_names = df_reg_metrics["Model"].tolist()
    r2_vals = df_reg_metrics["R2 Score"].tolist()
    bars1 = ax1.bar(reg_names, r2_vals, color=[PALETTE["muted"], PALETTE["accent"]], width=0.45)
    for bar in bars1:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.02,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax1.set_title("Regression: Test R2 Score", loc="left", pad=10)
    ax1.set_ylabel("R2 Score")
    ax1.set_ylim(0, 1.05)
    ax1.spines[["top", "right"]].set_visible(False)

    # Classification F1 comparison
    clf_names = df_clf_metrics["Model"].tolist()
    f1_vals = df_clf_metrics["F1 Score"].tolist()
    bars2 = ax2.bar(clf_names, f1_vals, color=[PALETTE["muted"], PALETTE["accent"]], width=0.45)
    for bar in bars2:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.02,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax2.set_title("Classification: Test F1 Score", loc="left", pad=10)
    ax2.set_ylabel("F1 Score")
    ax2.set_ylim(0, 1.05)
    ax2.spines[["top", "right"]].set_visible(False)

    p10 = str(out_path / "10_model_comparison.png")
    fig.tight_layout()
    fig.savefig(p10, dpi=150)
    plt.close(fig)
    created_charts.append(p10)

    return created_charts
