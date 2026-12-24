# Week 2 Day 1 - Feature Engineering & Encoding

## Encoding

- LabelEncoder: Churn -> No=0, Yes=1
- OrdinalEncoder: Contract -> Month-to-month=0, One year=1, Two year=2
- OneHotEncoder: gender aur InternetService ke liye

## Scaling

- StandardScaler, MinMaxScaler, RobustScaler - MonthlyCharges pe try kiya
- Plot: scaling_comparison.png - Before vs After Scaling

## Feature Selection

- SelectKBest (k=5) Top Features: tenure, MonthlyCharges, Contract_Ordinal, InternetService_Fiber optic, InternetService_No
