Artificial Intelligence
Assignment 2: Titanic Dataset Analysis
Objective: Build a predictive model for Titanic survival by performing data cleaning, feature
selection, and feature engineering. Submit all work on GitHub as a structured project.
Dataset
• Titanic - Machine Learning from Disaster
• CSV files:
o train.csv → includes target variable Survived
o test.csv → for final predictions (optional)
Project Structure (GitHub Submission)
Recommended GitHub folder layout:
titanic_assignment/
│
├── data/
│ ├── train.csv
│ └── test.csv
│
├── notebooks/
│ └── Titanic_Feature_Engineering.ipynb
│
├── scripts/
│ ├── data_cleaning.py
│ ├── feature_engineering.py
│ └── feature_selection.py
│
├── README.md
└── requirements.txt
• Students should use Jupyter Notebook for exploration, then modularize into scripts.
• README should explain:
o Approach
o Features engineered
o Data cleaning decisions
o Key findings
Assignment Tasks
Part 1: Data Cleaning (10 Marks)
1. Missing Value Handling
o Identify missing values in all columns
o Decide strategy:
§ Impute (mean/median/mode)
§ Indicator column (missing vs not missing)
§ Drop columns with too many missing values
2. Outlier Handling
o Detect outliers in numerical columns (Fare, Age)
o Transform or cap if necessary
3. Data Consistency
o Fix inconsistencies (e.g., Sex values: male/female)
o Remove duplicates if any
4. Deliverable
o Cleaned dataset stored as train_cleaned.csv
o Markdown section in notebook explaining each decision
Part 2: Feature Engineering (30 Marks)
1. Create Derived Features
o FamilySize = SibSp + Parch + 1
o IsAlone = 1 if FamilySize == 1 else 0
o Title extraction from Name (Mr, Mrs, Miss, etc.)
o Deck extraction from Cabin
o Age groups (Child, Teen, Adult, Senior)
o Fare per person = Fare / FamilySize
2. Categorical Encoding
o One-hot encode nominal features (Sex, Embarked, Title, Deck)
o Consider ordinal encoding if applicable (Pclass)
3. Interaction Features
o Optional: combine features for insight (e.g., Pclass × Fare, Age × Title)
4. Feature Transformations
o Log transform skewed features (Fare, Age)
o Standardize/scale features for distance-based models
5. Deliverable
o Notebook cells clearly showing each new feature
o Visualizations to justify transformations
Part 3: Feature Selection (10 Marks)
1. Correlation Analysis
o Remove highly correlated or redundant features
2. Feature Importance
o Use tree-based model (Random Forest) or other method
o Rank features
3. Recursive Feature Elimination (RFE)
o Optional for extra credit
4. Deliverable
o List of selected features for model
o Justification of why each feature was kept or dropped
Part 5: GitHub Submission Guidelines
1. Commit everything in a clean repo.
2. Include:
o README.md with:
§ Brief description
§ Instructions to run notebooks/scripts
§ Key observations
o requirements.txt
o Cleaned datasets (optional if large)
3. Proper commit messages for each major step.