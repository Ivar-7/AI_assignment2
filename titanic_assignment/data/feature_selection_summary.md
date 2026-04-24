# Feature Selection Summary

## Correlation Analysis
- Correlation threshold used: 0.95
- Features removed due to high correlation: 14

## Random Forest Feature Importance
- Candidate features after filtering: 43
- Selected features kept for model: 42

Top 10 features by importance:
- Title_Mr: 0.091074
- PassengerId: 0.089378
- Sex_female: 0.086188
- FarePerPerson: 0.073839
- Fare: 0.069618
- PclassFareInteraction: 0.069049
- FareLog: 0.067195
- Age: 0.066790
- AgeLog: 0.065811
- AgeTitleInteraction_Adult_Mr: 0.055489

## RFE (Optional Extra)
- RFE selected feature count: 15
- RFE output file: rfe_selected_features.txt

## Final Deliverables
- selected_features.csv
- feature_importance.csv
- feature_selection_summary.md
