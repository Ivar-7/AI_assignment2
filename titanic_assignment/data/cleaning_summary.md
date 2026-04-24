# Data Cleaning Summary

## Missing Value Handling
- Added indicator columns: AgeMissing, FareMissing, CabinMissing
- Imputed Age with median: 28.500
- Imputed Fare with median: 14.454
- Imputed Embarked with mode: S

## Outlier Handling
- Capped Age with IQR bounds: [1.000, 57.000]
- Capped Fare with IQR bounds: [-26.761, 65.656]

## Data Consistency
- Normalized Sex values to male/female/unknown
- Removed duplicates: 0 (rows before=712, after=712)

## Missing Values Before Cleaning
- Cabin: 552
- Age: 137
- Embarked: 2
- PassengerId: 0
- Name: 0
- Pclass: 0
- Survived: 0
- Sex: 0
- Parch: 0
- SibSp: 0
- Fare: 0
- Ticket: 0

## Missing Values After Cleaning
- Cabin: 552
- Survived: 0
- PassengerId: 0
- Name: 0
- Sex: 0
- Age: 0
- Pclass: 0
- SibSp: 0
- Parch: 0
- Ticket: 0
- Fare: 0
- Embarked: 0
- AgeMissing: 0
- FareMissing: 0
- CabinMissing: 0
