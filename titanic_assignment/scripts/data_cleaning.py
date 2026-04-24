from __future__ import annotations

from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
CLEAN_PATH = DATA_DIR / "train_cleaned.csv"
SUMMARY_PATH = DATA_DIR / "cleaning_summary.md"
RAW_SOURCE_PATH = DATA_DIR / "titanic_source.csv"

SOURCE_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"


def ensure_train_test_files() -> None:
    if TRAIN_PATH.exists() and TEST_PATH.exists():
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_SOURCE_PATH.exists():
        try:
            print(f"Downloading Titanic source dataset from {SOURCE_URL}")
            urlretrieve(SOURCE_URL, RAW_SOURCE_PATH)
        except (URLError, OSError) as exc:
            raise RuntimeError(
                "Unable to download Titanic dataset automatically. "
                "Please place train.csv and test.csv in data/."
            ) from exc

    source_df = pd.read_csv(RAW_SOURCE_PATH)

    # Keep an external-style test split without the target column.
    train_df, test_df = train_test_split(
        source_df,
        test_size=0.2,
        random_state=42,
        stratify=source_df["Survived"],
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.drop(columns=["Survived"]).to_csv(TEST_PATH, index=False)


def cap_iqr(df: pd.DataFrame, column: str) -> tuple[pd.DataFrame, float, float]:
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df[column] = df[column].clip(lower=lower, upper=upper)
    return df, float(lower), float(upper)


def clean_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    before_rows = len(df)
    duplicates = int(df.duplicated().sum())

    df = df.copy()

    # Consistency normalization.
    df["Sex"] = df["Sex"].astype(str).str.strip().str.lower()
    df.loc[~df["Sex"].isin(["male", "female"]), "Sex"] = "unknown"

    embarked_mode = df["Embarked"].mode(dropna=True)
    embarked_fill = embarked_mode.iloc[0] if not embarked_mode.empty else "S"

    # Missing-value indicators + imputations.
    df["AgeMissing"] = df["Age"].isna().astype(int)
    df["FareMissing"] = df["Fare"].isna().astype(int)
    df["CabinMissing"] = df["Cabin"].isna().astype(int)

    age_median = float(df["Age"].median())
    fare_median = float(df["Fare"].median())

    df["Age"] = df["Age"].fillna(age_median)
    df["Fare"] = df["Fare"].fillna(fare_median)
    df["Embarked"] = df["Embarked"].fillna(embarked_fill)

    df = df.drop_duplicates().reset_index(drop=True)

    df["Pclass"] = df["Pclass"].astype(int)
    df["SibSp"] = df["SibSp"].astype(int)
    df["Parch"] = df["Parch"].astype(int)

    df, age_lower, age_upper = cap_iqr(df, "Age")
    df, fare_lower, fare_upper = cap_iqr(df, "Fare")

    stats = {
        "rows_before": before_rows,
        "rows_after": int(len(df)),
        "duplicates_removed": duplicates,
        "age_median_imputation": age_median,
        "fare_median_imputation": fare_median,
        "embarked_fill": embarked_fill,
        "age_outlier_bounds": [age_lower, age_upper],
        "fare_outlier_bounds": [fare_lower, fare_upper],
    }

    return df, stats


def write_summary(stats: dict[str, object], missing_before: pd.Series, missing_after: pd.Series) -> None:
    lines = [
        "# Data Cleaning Summary",
        "",
        "## Missing Value Handling",
        "- Added indicator columns: AgeMissing, FareMissing, CabinMissing",
        f"- Imputed Age with median: {stats['age_median_imputation']:.3f}",
        f"- Imputed Fare with median: {stats['fare_median_imputation']:.3f}",
        f"- Imputed Embarked with mode: {stats['embarked_fill']}",
        "",
        "## Outlier Handling",
        (
            "- Capped Age with IQR bounds: "
            f"[{stats['age_outlier_bounds'][0]:.3f}, {stats['age_outlier_bounds'][1]:.3f}]"
        ),
        (
            "- Capped Fare with IQR bounds: "
            f"[{stats['fare_outlier_bounds'][0]:.3f}, {stats['fare_outlier_bounds'][1]:.3f}]"
        ),
        "",
        "## Data Consistency",
        "- Normalized Sex values to male/female/unknown",
        (
            f"- Removed duplicates: {stats['duplicates_removed']} "
            f"(rows before={stats['rows_before']}, after={stats['rows_after']})"
        ),
        "",
        "## Missing Values Before Cleaning",
    ]

    for col, value in missing_before.items():
        lines.append(f"- {col}: {int(value)}")

    lines.append("")
    lines.append("## Missing Values After Cleaning")

    for col, value in missing_after.items():
        lines.append(f"- {col}: {int(value)}")

    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_train_test_files()

    train_df = pd.read_csv(TRAIN_PATH)
    missing_before = train_df.isna().sum().sort_values(ascending=False)

    cleaned_df, stats = clean_training_data(train_df)
    missing_after = cleaned_df.isna().sum().sort_values(ascending=False)

    cleaned_df.to_csv(CLEAN_PATH, index=False)
    write_summary(stats, missing_before, missing_after)

    print("Data cleaning completed successfully.")
    print(f"Saved cleaned dataset: {CLEAN_PATH}")
    print(f"Saved summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
