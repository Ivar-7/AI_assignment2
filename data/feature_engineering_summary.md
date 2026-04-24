# Feature Engineering Summary

## Derived Features Created
- FamilySize = SibSp + Parch + 1
- IsAlone = 1 if FamilySize == 1 else 0
- Title extracted from Name
- Deck extracted from Cabin
- AgeGroup binned into Child/Teen/Adult/Senior
- FarePerPerson = Fare / FamilySize

## Encodings
- One-hot encoded: Sex, Embarked, Title, Deck, AgeGroup, AgeTitleInteraction
- Ordinal encoded Pclass into PclassOrdinal

## Transformations
- Log transformed Fare -> FareLog
- Log transformed Age -> AgeLog
- Standard-scaled numerical columns with *_scaled outputs
- Saved transformation visualizations: age_transform_comparison.png, fare_transform_comparison.png

Final row count: 712
Final column count: 61
