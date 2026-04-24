# Titanic Assignment - Data Cleaning, Feature Engineering, and Feature Selection

This project completes Assignment 2 end-to-end using a structured project layout.

## Project Structure
- `data/`
  - `train.csv`
  - `test.csv`
  - `train_cleaned.csv`
  - `train_features.csv`
  - `selected_features.csv`
- `notebooks/Titanic_Feature_Engineering.ipynb`
- `scripts/data_cleaning.py`
- `scripts/feature_engineering.py`
- `scripts/feature_selection.py`
- `requirements.txt`

## Approach
1. Data cleaning:
   - Missing values handled with median/mode + missing indicators.
   - Outliers capped for `Age` and `Fare` using IQR bounds.
   - Categorical consistency enforced and duplicates removed.
2. Feature engineering:
   - Derived features: `FamilySize`, `IsAlone`, `Title`, `Deck`, `AgeGroup`, `FarePerPerson`.
   - Encoding: one-hot for nominal categories and ordinal map for `Pclass`.
   - Transformations: log transforms for skewed columns and standard scaling for model columns.
3. Feature selection:
   - Correlation filter to reduce redundancy.
   - RandomForest feature importance ranking.
   - Selected feature list exported for model use.

## Run Instructions
```bash
pip install -r requirements.txt
python scripts/data_cleaning.py
python scripts/feature_engineering.py
python scripts/feature_selection.py
```

## Key Outputs
- `data/train_cleaned.csv`
- `data/train_features.csv`
- `data/selected_features.csv`
- `data/feature_importance.csv`
- `data/feature_selection_summary.md`
