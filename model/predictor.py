"""
Shared inference logic for the Smart Student Success Predictor.
Both the Streamlit (student) app and the Flet (teacher) app import this
module so the model-loading / prediction / recommendation code is written
only once, per the project's "reuse code" guideline.
"""
import os
import pickle

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

FEATURES = [
    "study_hours_per_week",
    "attendance_rate",
    "assignments_completed_pct",
    "previous_gpa",
    "participation_score",
    "sleep_hours",
    "extracurricular_hours",
]

FEATURE_LABELS = {
    "study_hours_per_week": "Study Hours / Week",
    "attendance_rate": "Attendance Rate (%)",
    "assignments_completed_pct": "Assignments Completed (%)",
    "previous_gpa": "Previous GPA",
    "participation_score": "Participation Score (0-10)",
    "sleep_hours": "Average Sleep (hrs/night)",
    "extracurricular_hours": "Extracurricular Hours / Week",
}

_model = None
_scaler = None


def _load():
    """Lazy-load model + scaler once, cached at module level."""
    global _model, _scaler
    if _model is None:
        with open(os.path.join(BASE, "student_model.pkl"), "rb") as f:
            _model = pickle.load(f)
    if _scaler is None:
        with open(os.path.join(BASE, "scaler.pkl"), "rb") as f:
            _scaler = pickle.load(f)
    return _model, _scaler


def predict_grade(student: dict) -> float:
    """student: dict with keys matching FEATURES. Returns predicted grade 0-100."""
    model, scaler = _load()
    try:
        x = np.array([[student[f] for f in FEATURES]], dtype=float)
    except KeyError as e:
        raise ValueError(f"Missing required feature: {e}")
    x_scaled = scaler.transform(x)
    pred = model.predict(x_scaled)[0]
    return float(np.clip(pred, 0, 100))


def risk_level(grade: float) -> str:
    if grade >= 80:
        return "Low Risk"
    elif grade >= 65:
        return "Medium Risk"
    else:
        return "High Risk"


def risk_color(level: str) -> str:
    return {"Low Risk": "#22c55e", "Medium Risk": "#f59e0b", "High Risk": "#ef4444"}.get(level, "#64748b")


def recommendations(student: dict, grade: float) -> list[str]:
    """Rule-based, personalized study recommendations derived from the
    student's weakest inputs relative to healthy targets."""
    tips = []

    if student["study_hours_per_week"] < 10:
        tips.append("Increase weekly study time toward at least 10-12 focused hours.")
    if student["attendance_rate"] < 85:
        tips.append("Improve class attendance — missed sessions are strongly linked to lower grades.")
    if student["assignments_completed_pct"] < 80:
        tips.append("Prioritize finishing all assignments; incomplete work is dragging down performance.")
    if student["participation_score"] < 5:
        tips.append("Participate more actively in class discussions and Q&A.")
    if abs(student["sleep_hours"] - 7.5) > 1.5:
        tips.append("Aim for 7-8 hours of sleep — both too little and too much sleep hurt focus.")
    if student["extracurricular_hours"] > 12:
        tips.append("Consider trimming extracurricular commitments to protect study time.")
    if student["previous_gpa"] < 2.5:
        tips.append("Book a session with an academic advisor to build stronger foundational skills.")

    if not tips:
        tips.append("Great habits! Keep up the consistent study routine and attendance.")

    return tips


def model_metrics() -> dict:
    import json
    with open(os.path.join(BASE, "metrics.json")) as f:
        return json.load(f)
