"""
Trains a small neural network (scikit-learn MLPRegressor) to predict a
student's final grade from study-habit / engagement features, then saves:
  - student_model.pkl   (the trained network)
  - scaler.pkl           (StandardScaler used on the features)
  - metrics.json         (MAE / R2 on the held-out test set)

Note: uses scikit-learn's MLPRegressor (a real feed-forward neural
network) instead of Keras/TensorFlow, since TensorFlow does not yet
support the newest Python releases on all platforms. This keeps the
project installable with zero Python-version juggling. If your
environment does support TensorFlow, feel free to swap this for a
Keras Sequential model instead — predictor.py only needs a `.predict()`
call for a joblib/pickle-loaded model, so either works.
"""
import json
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor

FEATURES = [
    "study_hours_per_week",
    "attendance_rate",
    "assignments_completed_pct",
    "previous_gpa",
    "participation_score",
    "sleep_hours",
    "extracurricular_hours",
]
TARGET = "final_grade"

BASE = "/home/claude/student_success_predictor"

df = pd.read_csv(f"{BASE}/data/student_data.csv")
X = df[FEATURES].values
y = df[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = MLPRegressor(
    hidden_layer_sizes=(64, 32, 16),
    activation="relu",
    solver="adam",
    alpha=0.001,
    learning_rate_init=0.005,
    max_iter=2000,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=20,
    random_state=42,
)
model.fit(X_train_s, y_train)

preds = model.predict(X_test_s)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print(f"Test MAE: {mae:.2f} grade points")
print(f"Test R^2: {r2:.3f}")
print(f"Iterations trained: {model.n_iter_}")

with open(f"{BASE}/model/student_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open(f"{BASE}/model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open(f"{BASE}/model/metrics.json", "w") as f:
    json.dump({
        "mae": round(float(mae), 3),
        "r2": round(float(r2), 3),
        "epochs_trained": int(model.n_iter_),
        "features": FEATURES,
    }, f, indent=2)

print("Saved model, scaler, and metrics.")

