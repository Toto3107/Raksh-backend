# predict_api.py
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)

# ---- Config / filenames (adjust if needed) ----
MODEL_FEAS_PATH = "raksh_feasibility_model.pkl"
MODEL_DEPTH_PATH = "raksh_depth_model.pkl"
FEATURES_PATH = "raksh_features.pkl"
DATA_CSV = "raksh_dataset.csv"

# ---- Load models & metadata (fail early if missing) ----
missing = []
for f in (MODEL_FEAS_PATH, MODEL_DEPTH_PATH, FEATURES_PATH, DATA_CSV):
    if not os.path.exists(f):
        missing.append(f)
if missing:
    raise FileNotFoundError(
        f"Missing files. Please run training and ensure the following files exist in project dir: {missing}"
    )

feas_model = joblib.load(MODEL_FEAS_PATH)
depth_model = joblib.load(MODEL_DEPTH_PATH)
features = joblib.load(FEATURES_PATH)  # list of feature column names used during training

# ---- Load raw CSV and prepare two views:
#   1) location_df (just lat/lon) for nearest neighbor lookup
#   2) full_preprocessed_df aligned to 'features' for model input
raw_df = pd.read_csv(DATA_CSV)

# Ensure lat/lon exist in raw CSV
if not {"latitude", "longitude"}.issubset(set(raw_df.columns)):
    raise ValueError("raksh_dataset.csv must contain 'latitude' and 'longitude' columns.")

# Preserve a copy of raw lat/lon (before dummies)
location_df = raw_df[["latitude", "longitude"]].copy()

# Preprocess raw_df exactly like training:
# Drop columns that training dropped (if present)
raw_pre = raw_df.copy()
for c in ["id", "last_measured_date"]:
    if c in raw_pre.columns:
        raw_pre.drop(columns=c, inplace=True)

# Fill numeric NaNs with mean
num_cols = raw_pre.select_dtypes(include=np.number).columns
raw_pre[num_cols] = raw_pre[num_cols].fillna(raw_pre[num_cols].mean())

# One-hot encode categorical columns (drop_first=True as in training)
cat_cols = raw_pre.select_dtypes(include="object").columns.tolist()
if cat_cols:
    raw_pre = pd.get_dummies(raw_pre, columns=cat_cols, drop_first=True)

# Reindex columns to match training features (fill missing with 0)
raw_pre = raw_pre.reindex(columns=features, fill_value=0)

# Build NearestNeighbors on location_df
nn = NearestNeighbors(n_neighbors=1)
nn.fit(location_df.values)

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Raksh Prediction API running", "endpoints": ["/predict"]})

@app.route("/predict", methods=["POST"])
def predict():
    """
    Expects JSON body:
    {
      "latitude": 26.89,
      "longitude": 75.74
      // optional: you may include other fields in future, but algorithm finds nearest row
    }
    """
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Missing JSON body"}), 400

    if "latitude" not in data or "longitude" not in data:
        return jsonify({"error": "Please provide 'latitude' and 'longitude' in JSON body."}), 400

    try:
        lat = float(data["latitude"])
        lon = float(data["longitude"])
    except Exception as e:
        return jsonify({"error": "latitude/longitude must be numeric"}), 400

    # Find nearest row index (based on original CSV lat/lon)
    dist, idx_arr = nn.kneighbors([[lat, lon]], return_distance=True)
    idx = int(idx_arr[0][0])
    nearest_distance = float(dist[0][0])

    # Extract the preprocessed feature row for that index
    sample_features = raw_pre.iloc[[idx]]  # DataFrame with correct columns

    # Prediction (models expect same column order & names)
    # Wrap in try/except to return useful error if mismatch happens
    try:
        feas_pred = feas_model.predict(sample_features)[0]
        depth_pred = depth_model.predict(sample_features)[0]
    except Exception as e:
        return jsonify({
            "error": "Model prediction failed. Possible feature mismatch.",
            "details": str(e)
        }), 500

    # Optionally compute a confidence/probability if classifier supports it
    prob = None
    if hasattr(feas_model, "predict_proba"):
        try:
            prob = float(feas_model.predict_proba(sample_features)[0].max())
        except Exception:
            prob = None

    response = {
        "input": {"latitude": lat, "longitude": lon},
        "nearest_dataset_index": idx,
        "nearest_distance": round(nearest_distance, 6),
        "feasibility_binary": int(feas_pred),
        "feasibility_label": "Feasible" if int(feas_pred) == 1 else "Not Feasible",
        "feasibility_confidence": round(prob, 3) if prob is not None else None,
        "recommended_depth_m": round(float(depth_pred), 2)
    }

    # Extra: include a short explanation (top features) if you want in future
    return jsonify(response), 200

if __name__ == "__main__":
    # For dev only: use debug=True locally. For production deploy with Gunicorn/uvicorn.
    app.run(host="0.0.0.0", port=5000, debug=True)
