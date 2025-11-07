import pandas as pd
import numpy as np
import joblib
from sklearn.neighbors import NearestNeighbors

print("🌍 Raksh Borewell Prediction System")

# =========================
# 1. Load Models and Data
# =========================
clf = joblib.load("raksh_feasibility_model.pkl")
reg = joblib.load("raksh_depth_model.pkl")
features = joblib.load("raksh_features.pkl")

df = pd.read_csv("raksh_dataset.csv")

# Preprocess dataset same as training
df.drop(columns=["id", "last_measured_date"], inplace=True, errors="ignore")
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
cat_cols = df.select_dtypes(include="object").columns
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Ensure same columns as model
df = df.reindex(columns=features, fill_value=0)

# For location-based lookup
location_df = df[["latitude", "longitude"]].copy()

# =========================
# 2. Input Coordinates
# =========================
lat = float(input("Enter latitude: "))
lon = float(input("Enter longitude: "))

# =========================
# 3. Find Nearest Data Point
# =========================
neigh = NearestNeighbors(n_neighbors=1)
neigh.fit(location_df)
_, idx_array = neigh.kneighbors([[lat, lon]])
nearest_row = df.iloc[idx_array[0][0]].values.reshape(1, -1)

# =========================
# 4. Predict
# =========================
feasibility_pred = clf.predict(nearest_row)[0]
depth_pred = reg.predict(nearest_row)[0]

# =========================
# 5. Display Results
# =========================
print("\n🔹 Prediction Result:")
print(f"Nearest location found at index: {idx_array[0][0]}")
print(f"Predicted Borewell Feasibility: {'✅ Feasible' if feasibility_pred == 1 else '❌ Not Feasible'}")
print(f"Recommended Depth: {round(depth_pred, 2)} meters")
