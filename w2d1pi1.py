import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

data = {
    'gender': ['Female','Male','Male','Female','Female','Male'],
    'Contract': ['Month-to-month','One year','Month-to-month','Two year','Month-to-month','One year'],
    'InternetService': ['DSL','Fiber optic','DSL','No','Fiber optic','DSL'],
    'tenure': [1, 34, 2, 45, 3, 22],
    'MonthlyCharges': [29.85, 56.95, 53.85, 42.30, 70.70, 60.50],
    'Churn': ['No','No','Yes','No','Yes','No']
}
df = pd.DataFrame(data)
print(df)

# 1. LabelEncoder - Churn ke liye
le = LabelEncoder()
df['Churn_Label'] = le.fit_transform(df['Churn'])
print("\nLabelEncoder Churn:", list(le.classes_))
print(df[['Churn','Churn_Label']])

# 2. OrdinalEncoder - Contract ke liye (order hai)
oe = OrdinalEncoder(categories=[['Month-to-month','One year','Two year']])
df['Contract_Ordinal'] = oe.fit_transform(df[['Contract']])
print("\nOrdinalEncoder Contract:")
print(df[['Contract','Contract_Ordinal']])

# 3. OneHotEncoder - gender aur InternetService ke liye
ohe = OneHotEncoder(sparse_output=False)
encoded = ohe.fit_transform(df[['gender','InternetService']])
encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(['gender','InternetService']))
print("\nOneHotEncoder:")
print(encoded_df)



import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif

# 2. Scaling - MonthlyCharges pe teeno try karo
for name, scaler in [
    ('Standard', StandardScaler()),
    ('MinMax', MinMaxScaler()),
    ('Robust', RobustScaler())
]:
    scaled = scaler.fit_transform(df[['MonthlyCharges']])
    print(f"\n{name} Scaler MonthlyCharges:")
    print([round(x[0], 2) for x in scaled])

# Plot - pehle aur baad me
plt.figure(figsize=(8,4))
plt.hist(df['MonthlyCharges'], bins=5, alpha=0.5, label='Before Scaling')
plt.hist(StandardScaler().fit_transform(df[['MonthlyCharges']]), bins=5, alpha=0.5, label='After Standard Scaling')
plt.legend()
plt.title('Before vs After Scaling - MonthlyCharges')
plt.savefig('scaling_comparison.png')
plt.close()

# 3. SelectKBest - Top 5 features
X = pd.concat([df[['tenure','MonthlyCharges','Contract_Ordinal']], encoded_df], axis=1)
y = df['Churn_Label']

selector = SelectKBest(score_func=f_classif, k=5)
X_new = selector.fit_transform(X, y)

print("\nAll Features:", list(X.columns))
print("Scores:", [round(s,2) for s in selector.scores_])
print("Top 5 Selected Features:", list(X.columns[selector.get_support()]))