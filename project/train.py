import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, r2_score, mean_absolute_error
import joblib

print("🚀 Training started for Raksh Models...")

# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv("raksh_dataset.csv")
print(f"✅ Dataset loaded successfully: {df.shape}")

# =========================
# 2. Data Cleaning
# =========================
df.drop(columns=["id", "last_measured_date"], inplace=True, errors="ignore")

# Fill missing numeric values
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

# Encode categoricals
cat_cols = df.select_dtypes(include="object").columns
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# =========================
# 3. Split Features/Targets
# =========================
X = df.drop(["feasible_borewell", "recommended_depth_m"], axis=1)
y_class = df["feasible_borewell"]
y_reg = df["recommended_depth_m"]

# =========================
# 4. Train-Test Split
# =========================
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_class, test_size=0.2, random_state=42)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_reg, test_size=0.2, random_state=42)

# =========================
# 5. Train Classifier
# =========================
clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
clf.fit(X_train_c, y_train_c)
y_pred_c = clf.predict(X_test_c)

print("\n📊 Classification Report (Feasibility):")
print(classification_report(y_test_c, y_pred_c))
print("Confusion Matrix:\n", confusion_matrix(y_test_c, y_pred_c))

# =========================
# 6. Train Regressor
# =========================
reg = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
reg.fit(X_train_r, y_train_r)
y_pred_r = reg.predict(X_test_r)

print("\n📈 Regression Report (Depth):")
print("R² Score:", round(r2_score(y_test_r, y_pred_r), 3))
print("MAE:", round(mean_absolute_error(y_test_r, y_pred_r), 2))

# =========================
# 7. Save Models + Metadata
# =========================
joblib.dump(clf, "raksh_feasibility_model.pkl")
joblib.dump(reg, "raksh_depth_model.pkl")
joblib.dump(list(X.columns), "raksh_features.pkl")
print("\n💾 Models and feature columns saved successfully!")

print("\n✅ Training completed successfully!")
