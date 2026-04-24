from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
CLEAN_PATH = DATA_DIR / "train_cleaned.csv"
FEATURES_PATH = DATA_DIR / "train_features.csv"
SUMMARY_PATH = DATA_DIR / "feature_engineering_summary.md"
AGE_PLOT_PATH = DATA_DIR / "age_transform_comparison.png"
FARE_PLOT_PATH = DATA_DIR / "fare_transform_comparison.png"

TITLE_MAP = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    "Lady": "Rare",
    "Countess": "Rare",
    "Capt": "Rare",
    "Col": "Rare",
    "Don": "Rare",
    "Dr": "Rare",
    "Major": "Rare",
    "Rev": "Rare",
    "Sir": "Rare",
    "Jonkheer": "Rare",
    "Dona": "Rare",
}


def extract_title(name: str) -> str:
    if not isinstance(name, str) or "," not in name or "." not in name:
        return "Unknown"

    title = name.split(",", 1)[1].split(".", 1)[0].strip()
    title = TITLE_MAP.get(title, title)

    frequent_titles = {"Mr", "Mrs", "Miss", "Master", "Rare"}
    return title if title in frequent_titles else "Rare"


def extract_deck(cabin: object) -> str:
    if isinstance(cabin, str) and cabin.strip():
        return cabin.strip()[0]
    return "U"


def build_age_group(series: pd.Series) -> pd.Series:
    bins = [0, 12, 19, 60, 200]
    labels = ["Child", "Teen", "Adult", "Senior"]
    return pd.cut(series, bins=bins, labels=labels, include_lowest=True)


def main() -> None:
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(
            "train_cleaned.csv not found. Run scripts/data_cleaning.py first."
        )

    df = pd.read_csv(CLEAN_PATH)

    # Required derived features.
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["Title"] = df["Name"].apply(extract_title)
    df["Deck"] = df["Cabin"].apply(extract_deck)
    df["AgeGroup"] = build_age_group(df["Age"]).astype(str)
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"].replace(0, 1)

    # Optional interaction features.
    df["PclassFareInteraction"] = df["Pclass"] * df["Fare"]
    df["AgeTitleInteraction"] = df["AgeGroup"] + "_" + df["Title"]

    # Transform skewed numerical columns.
    df["FareLog"] = np.log1p(df["Fare"])
    df["AgeLog"] = np.log1p(df["Age"])

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(df["Age"], bins=20)
    plt.title("Age (Original)")
    plt.subplot(1, 2, 2)
    plt.hist(df["AgeLog"], bins=20)
    plt.title("AgeLog (log1p)")
    plt.tight_layout()
    plt.savefig(AGE_PLOT_PATH, dpi=150)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(df["Fare"], bins=20)
    plt.title("Fare (Original)")
    plt.subplot(1, 2, 2)
    plt.hist(df["FareLog"], bins=20)
    plt.title("FareLog (log1p)")
    plt.tight_layout()
    plt.savefig(FARE_PLOT_PATH, dpi=150)
    plt.close()

    # Ordinal handling for Pclass.
    pclass_map = {1: 3, 2: 2, 3: 1}
    df["PclassOrdinal"] = df["Pclass"].map(pclass_map).fillna(0).astype(int)

    nominal_cols = ["Sex", "Embarked", "Title", "Deck", "AgeGroup", "AgeTitleInteraction"]
    encoded_df = pd.get_dummies(df, columns=nominal_cols, drop_first=False)

    scale_columns = [
        "Age",
        "Fare",
        "SibSp",
        "Parch",
        "FamilySize",
        "FarePerPerson",
        "PclassFareInteraction",
        "FareLog",
        "AgeLog",
    ]

    scaler = StandardScaler()
    scaled_matrix = scaler.fit_transform(encoded_df[scale_columns])

    for idx, col in enumerate(scale_columns):
        encoded_df[f"{col}_scaled"] = scaled_matrix[:, idx]

    encoded_df.to_csv(FEATURES_PATH, index=False)

    summary_lines = [
        "# Feature Engineering Summary",
        "",
        "## Derived Features Created",
        "- FamilySize = SibSp + Parch + 1",
        "- IsAlone = 1 if FamilySize == 1 else 0",
        "- Title extracted from Name",
        "- Deck extracted from Cabin",
        "- AgeGroup binned into Child/Teen/Adult/Senior",
        "- FarePerPerson = Fare / FamilySize",
        "",
        "## Encodings",
        "- One-hot encoded: Sex, Embarked, Title, Deck, AgeGroup, AgeTitleInteraction",
        "- Ordinal encoded Pclass into PclassOrdinal",
        "",
        "## Transformations",
        "- Log transformed Fare -> FareLog",
        "- Log transformed Age -> AgeLog",
        "- Standard-scaled numerical columns with *_scaled outputs",
        "- Saved transformation visualizations: age_transform_comparison.png, fare_transform_comparison.png",
        "",
        f"Final row count: {len(encoded_df)}",
        f"Final column count: {len(encoded_df.columns)}",
    ]

    SUMMARY_PATH.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("Feature engineering completed successfully.")
    print(f"Saved engineered dataset: {FEATURES_PATH}")
    print(f"Saved summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
