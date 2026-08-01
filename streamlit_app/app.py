import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from predictor import predict_grade, risk_level, risk_color, recommendations, model_metrics, FEATURES  # noqa: E402

st.set_page_config(page_title="Smart Student Success Predictor", page_icon="📚", layout="wide")

st.markdown(
    """
    <style>
    .big-grade {font-size: 4rem; font-weight: 800; margin-bottom: 0;}
    .risk-badge {display:inline-block; padding: 6px 18px; border-radius: 999px;
                 color: white; font-weight: 600; font-size: 0.95rem;}
    .tip-card {background: #f8fafc; border-left: 4px solid #6366f1; padding: 12px 16px;
               border-radius: 8px; margin-bottom: 8px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📚 Smart Student Success Predictor")
st.caption("Enter your study habits and engagement to see your predicted final grade and get personalized tips.")

with st.sidebar:
    st.header("Your Study Profile")
    study_hours = st.slider("Study hours per week", 0.0, 40.0, 12.0, 0.5)
    attendance = st.slider("Attendance rate (%)", 30.0, 100.0, 85.0, 1.0)
    assignments = st.slider("Assignments completed (%)", 0.0, 100.0, 80.0, 1.0)
    prev_gpa = st.slider("Previous GPA", 0.5, 4.0, 3.0, 0.05)
    participation = st.slider("Class participation (0-10)", 0.0, 10.0, 6.0, 0.5)
    sleep = st.slider("Average sleep (hrs/night)", 3.0, 10.0, 7.0, 0.5)
    extracurricular = st.slider("Extracurricular hours/week", 0.0, 20.0, 4.0, 0.5)

    predict_btn = st.button("🔮 Predict My Grade", width="stretch", type="primary")

student = dict(
    study_hours_per_week=study_hours,
    attendance_rate=attendance,
    assignments_completed_pct=assignments,
    previous_gpa=prev_gpa,
    participation_score=participation,
    sleep_hours=sleep,
    extracurricular_hours=extracurricular,
)

if "history" not in st.session_state:
    st.session_state.history = []

if predict_btn:
    try:
        with st.spinner("Running the neural network..."):
            grade = predict_grade(student)
            level = risk_level(grade)
            tips = recommendations(student, grade)
        st.session_state.last = (grade, level, tips)
        st.session_state.history.append(grade)
    except Exception as e:
        st.error(f"Something went wrong with the prediction: {e}")

if "last" in st.session_state:
    grade, level, tips = st.session_state.last
    col1, col2 = st.columns([1, 1.4])

    with col1:
        st.markdown("### Predicted Final Grade")
        st.markdown(f'<p class="big-grade">{grade:.1f}</p>', unsafe_allow_html=True)
        st.markdown(
            f'<span class="risk-badge" style="background:{risk_color(level)}">{level}</span>',
            unsafe_allow_html=True,
        )

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=grade,
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": risk_color(level)},
                "steps": [
                    {"range": [0, 65], "color": "#fee2e2"},
                    {"range": [65, 80], "color": "#fef3c7"},
                    {"range": [80, 100], "color": "#dcfce7"},
                ],
            },
            domain={"x": [0, 1], "y": [0, 1]},
        ))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.markdown("### Personalized Recommendations")
        for tip in tips:
            st.markdown(f'<div class="tip-card">💡 {tip}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### What-If: Impact of Study Hours")
    what_if_hours = np.linspace(0, 40, 21)
    what_if_grades = []
    for h in what_if_hours:
        s = dict(student)
        s["study_hours_per_week"] = h
        what_if_grades.append(predict_grade(s))
    wdf = pd.DataFrame({"Study Hours/Week": what_if_hours, "Predicted Grade": what_if_grades})
    st.line_chart(wdf.set_index("Study Hours/Week"))
    st.caption("This shows how your predicted grade would change if you only adjusted your weekly study hours, holding everything else constant.")

else:
    st.info("Adjust your profile in the sidebar and click **Predict My Grade** to get started.")

with st.expander("📊 Model performance"):
    m = model_metrics()
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean Absolute Error", f"{m['mae']} pts")
    c2.metric("R² Score", m["r2"])
    c3.metric("Epochs Trained", m["epochs_trained"])
