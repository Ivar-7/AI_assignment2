from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
FEATURES_PATH = DATA_DIR / "train_features.csv"
SELECTED_PATH = DATA_DIR / "selected_features.csv"
IMPORTANCE_PATH = DATA_DIR / "feature_importance.csv"
SUMMARY_PATH = DATA_DIR / "feature_selection_summary.md"
RFE_PATH = DATA_DIR / "rfe_selected_features.txt"

CORRELATION_THRESHOLD = 0.95


def correlation_filter(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, list[str]]:
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    filtered_df = df.drop(columns=to_drop)
    return filtered_df, to_drop


def main() -> None:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            "train_features.csv not found. Run scripts/feature_engineering.py first."
        )

    df = pd.read_csv(FEATURES_PATH)

    if "Survived" not in df.columns:
        raise ValueError("Target column 'Survived' is missing from engineered dataset.")

    y = df["Survived"].astype(int)

    drop_non_model = [
        "Name",
        "Ticket",
        "Cabin",
    ]
    x_raw = df.drop(columns=[col for col in drop_non_model if col in df.columns] + ["Survived"])

    x_numeric = x_raw.select_dtypes(include=["number", "bool"]).copy()
    x_numeric = x_numeric.astype(float)

    x_filtered, corr_dropped = correlation_filter(x_numeric, CORRELATION_THRESHOLD)

    model = RandomForestClassifier(n_estimators=400, random_state=42)
    model.fit(x_filtered, y)

    importance_df = pd.DataFrame(
        {
            "feature": x_filtered.columns,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    # Keep features with non-zero importance.
    selected_features = importance_df.loc[importance_df["importance"] > 0, "feature"].tolist()

    if not selected_features:
        selected_features = importance_df.head(min(10, len(importance_df))).feature.tolist()

    selected_df = x_filtered[selected_features].copy()
    selected_df["Survived"] = y.values

    selected_df.to_csv(SELECTED_PATH, index=False)
    importance_df.to_csv(IMPORTANCE_PATH, index=False)

    rfe_selected: list[str] = []
    try:
        estimator = LogisticRegression(max_iter=5000, solver="liblinear")
        n_select = min(15, max(1, x_filtered.shape[1] // 2))
        rfe = RFE(estimator=estimator, n_features_to_select=n_select)
        rfe.fit(x_filtered, y)
        rfe_selected = x_filtered.columns[rfe.support_].tolist()
        RFE_PATH.write_text("\n".join(rfe_selected) + "\n", encoding="utf-8")
    except Exception:
        RFE_PATH.write_text(
            "RFE could not be completed with current feature set and estimator.\n",
            encoding="utf-8",
        )

    top_features = importance_df.head(10)

    summary_lines = [
        "# Feature Selection Summary",
        "",
        "## Correlation Analysis",
        f"- Correlation threshold used: {CORRELATION_THRESHOLD}",
        f"- Features removed due to high correlation: {len(corr_dropped)}",
        "",
        "## Random Forest Feature Importance",
        f"- Candidate features after filtering: {x_filtered.shape[1]}",
        f"- Selected features kept for model: {len(selected_features)}",
        "",
        "Top 10 features by importance:",
    ]

    for _, row in top_features.iterrows():
        summary_lines.append(f"- {row['feature']}: {row['importance']:.6f}")

    summary_lines.extend(
        [
            "",
            "## RFE (Optional Extra)",
            f"- RFE selected feature count: {len(rfe_selected)}",
            f"- RFE output file: {RFE_PATH.name}",
            "",
            "## Final Deliverables",
            "- selected_features.csv",
            "- feature_importance.csv",
            "- feature_selection_summary.md",
        ]
    )

    SUMMARY_PATH.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("Feature selection completed successfully.")
    print(f"Saved selected features dataset: {SELECTED_PATH}")
    print(f"Saved importance ranking: {IMPORTANCE_PATH}")
    print(f"Saved summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
