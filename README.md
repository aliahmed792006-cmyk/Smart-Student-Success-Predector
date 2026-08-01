# Smart Student Success Predictor

**Encrypt-Core Scholarship Program — Final Project (AI for App & Web Development)**

An application that predicts a student's final grade from study habits and
engagement data using a neural network (scikit-learn MLPRegressor), and
surfaces personalized improvement recommendations. Built with **both**:

- 🖥️ **Desktop app (Flet)** — Teacher Dashboard: add students, see predictions, class-wide risk summary.
- 🌐 **Web app (Streamlit)** — Student self-check tool: predict your own grade, see a gauge, tips, and a what-if chart.

## Project Structure

```
student_success_predictor/
├── data/
│   └── generate_data.py       # generates the synthetic training dataset
│   └── student_data.csv       # generated dataset (1200 rows)
├── model/
│   ├── train_model.py         # builds & trains the neural network (MLPRegressor)
│   ├── predictor.py           # SHARED inference module (used by both apps)
│   ├── student_model.pkl      # trained model
│   ├── scaler.pkl             # feature scaler (StandardScaler)
│   └── metrics.json           # test-set MAE / R²
├── streamlit_app/
│   └── app.py                 # student-facing web app
├── flet_app/
│   └── app.py                 # teacher-facing desktop app
├── requirements.txt
└── README.md
```

> **Note on the model:** This uses scikit-learn's `MLPRegressor` — a real
> feed-forward neural network — instead of Keras/TensorFlow, because
> TensorFlow does not yet support the newest Python releases on all
> platforms and this keeps setup painless. If your course specifically
> requires Keras/TensorFlow, install Python 3.11 or 3.12 (TensorFlow's
> supported versions), then swap the model code in `train_model.py` for
> a `keras.Sequential` model and save with `model.save(...)` — everything
> else (data, apps, predictor.py's `.predict()` interface) stays the same.

> **Note on data:** No real dataset was provided, so `generate_data.py`
> creates a realistic synthetic dataset (study hours, attendance,
> assignment completion, previous GPA, participation, sleep,
> extracurricular load → final grade). To use a real dataset instead
> (e.g. the UCI Student Performance dataset), just replace
> `data/student_data.csv` with the same column names used in
> `model/train_model.py`, and re-run the training step.

## Features

- **Neural network** (scikit-learn MLPRegressor, 3 hidden layers) predicts a
  0–100 final grade from 7 engagement features.
- **Risk classification** (Low / Medium / High) derived from the predicted grade.
- **Personalized recommendations** generated from which of the student's
  inputs deviate most from healthy targets.
- **Interactive visualizations**: prediction gauge and a "what-if" chart
  (Streamlit), class summary cards and a sortable roster table (Flet).
- **Shared inference module** (`model/predictor.py`) — model-loading,
  prediction, and recommendation logic is written once and imported by
  both apps, avoiding duplication.
- **Error handling** — both apps validate inputs and show friendly
  messages instead of crashing on bad input.

## Setup

```bash
cd student_success_predictor
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Regenerate data & retrain the model (optional — pretrained files are included)

```bash
python3 data/generate_data.py
python3 model/train_model.py
```

This prints the test-set MAE/R² and writes `student_model.pkl`,
`scaler.pkl`, and `metrics.json` into `model/`.

## 2. Run the Streamlit web app (students)

```bash
streamlit run streamlit_app/app.py
```

Opens at `http://localhost:8501`. Adjust the sliders in the sidebar and
click **Predict My Grade** to see your predicted grade, risk level,
tailored tips, and a what-if study-hours chart.

## 3. Run the Flet desktop app (teachers)

```bash
python3 flet_app/app.py
```

Opens as a native desktop window. Fill in a student's profile, click
**Add Student & Predict** to add them to the roster — the class summary
cards (average grade, risk counts) update automatically. Click
**Clear Roster** to reset.

> If you'd rather run the Flet app in a browser instead of a native
> window, change the last line of `flet_app/app.py` to
> `ft.run(main, view=ft.AppView.WEB_BROWSER)`.

## Model Performance

Current metrics (see `model/metrics.json`, regenerate via `train_model.py`):

| Metric | Value |
|---|---|
| Mean Absolute Error | ~4.6 grade points |
| R² Score | ~0.62 |

## Input Features

| Feature | Description |
|---|---|
| `study_hours_per_week` | Self-reported weekly study hours |
| `attendance_rate` | % of classes attended |
| `assignments_completed_pct` | % of assignments turned in |
| `previous_gpa` | GPA from the prior term (0.5–4.0) |
| `participation_score` | Class participation, 0–10 |
| `sleep_hours` | Average nightly sleep |
| `extracurricular_hours` | Weekly extracurricular commitment |

## Tech Stack

Python · scikit-learn · pandas/numpy · Streamlit · Plotly · Flet
