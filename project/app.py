import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, r2_score, mean_absolute_error
import joblib
import matplotlib.pyplot as plt

# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv('raksh_dataset.csv')

print("Dataset Loaded ✅")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# =========================
# 2. Data Cleaning
# =========================
df['recommended_depth_m'].fillna(df['recommended_depth_m'].mean(), inplace=True)

# Drop unused columns
drop_cols = ['id', 'last_measured_date']
df.drop(columns=[col for col in drop_cols if col in df.columns], inplace=True)

# Identify categorical columns
categorical_cols = df.select_dtypes(include='object').columns.tolist()
print("Categorical Columns:", categorical_cols)

# Encode categoricals
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# =========================
# 3. Classification Model (Feasibility)
# =========================
X_cls = df.drop(['feasible_borewell', 'recommended_depth_m'], axis=1)
y_cls = df['feasible_borewell']

X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)

clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=4,
    random_state=42
)
clf.fit(X_train_cls, y_train_cls)

y_pred_cls = clf.predict(X_test_cls)

print("\n--- Classification Report (Feasibility) ---")
print(classification_report(y_test_cls, y_pred_cls))
print("Confusion Matrix:\n", confusion_matrix(y_test_cls, y_pred_cls))

# =========================
# 4. Regression Model (Recommended Depth)
# =========================
X_reg = df.drop(['feasible_borewell', 'recommended_depth_m'], axis=1)
y_reg = df['recommended_depth_m']

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

reg = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=4,
    random_state=42
)
reg.fit(X_train_reg, y_train_reg)

y_pred_reg = reg.predict(X_test_reg)

print("\n--- Regression Report (Recommended Depth) ---")
print('R2 Score:', round(r2_score(y_test_reg, y_pred_reg), 3))
print('MAE:', round(mean_absolute_error(y_test_reg, y_pred_reg), 3))

# =========================
# 5. Feature Importance Visualization
# =========================
plt.figure(figsize=(10,5))
pd.Series(clf.feature_importances_, index=X_cls.columns).nlargest(10).plot(kind='barh', color='teal')
plt.title("Top 10 Features (Feasibility)")
plt.show()

plt.figure(figsize=(10,5))
pd.Series(reg.feature_importances_, index=X_reg.columns).nlargest(10).plot(kind='barh', color='navy')
plt.title("Top 10 Features (Recommended Depth)")
plt.show()

# =========================
# 6. Save Models
# =========================
joblib.dump(clf, 'raksh_feasibility_model.pkl')
joblib.dump(reg, 'raksh_depth_model.pkl')

print("\nModels saved successfully ✅")
