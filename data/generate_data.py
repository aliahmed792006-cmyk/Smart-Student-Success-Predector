"""
Generates a synthetic 'student success' dataset.
In a real submission you would swap this for a real dataset
(e.g. UCI Student Performance dataset) — this script exists so the
whole pipeline (data -> model -> apps) runs end-to-end out of the box.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 1200

study_hours = np.clip(np.random.normal(12, 5, N), 0, 40)          # hrs/week
attendance_rate = np.clip(np.random.normal(85, 12, N), 30, 100)    # %
assignments_completed_pct = np.clip(np.random.normal(80, 15, N), 0, 100)
previous_gpa = np.clip(np.random.normal(2.9, 0.6, N), 0.5, 4.0)
participation_score = np.clip(np.random.normal(6, 2, N), 0, 10)    # 0-10 scale
sleep_hours = np.clip(np.random.normal(6.8, 1.3, N), 3, 10)
extracurricular_hours = np.clip(np.random.normal(4, 3, N), 0, 20)

# Ground-truth relationship (with noise) used to generate a final grade 0-100
final_grade = (
    18
    + study_hours * 0.85
    + attendance_rate * 0.22
    + assignments_completed_pct * 0.15
    + previous_gpa * 5.5
    + participation_score * 1.0
    - np.abs(sleep_hours - 7.5) * 1.8          # sleep sweet spot ~7.5h
    - np.clip(extracurricular_hours - 8, 0, None) * 0.8  # too much extracurricular hurts
    + np.random.normal(0, 6, N)                 # noise
)
final_grade = np.clip(final_grade, 0, 100)

df = pd.DataFrame({
    "study_hours_per_week": study_hours.round(1),
    "attendance_rate": attendance_rate.round(1),
    "assignments_completed_pct": assignments_completed_pct.round(1),
    "previous_gpa": previous_gpa.round(2),
    "participation_score": participation_score.round(1),
    "sleep_hours": sleep_hours.round(1),
    "extracurricular_hours": extracurricular_hours.round(1),
    "final_grade": final_grade.round(1),
})

df.to_csv("/home/claude/student_success_predictor/data/student_data.csv", index=False)
print(df.describe())
print("\nSaved", len(df), "rows to student_data.csv")
