import os
import sys

import flet as ft

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from predictor import predict_grade, risk_level, risk_color, recommendations, model_metrics  # noqa: E402

FIELDS = [
    ("name", "Student Name", None),
    ("study_hours_per_week", "Study Hours / Week", 12.0),
    ("attendance_rate", "Attendance Rate (%)", 85.0),
    ("assignments_completed_pct", "Assignments Completed (%)", 80.0),
    ("previous_gpa", "Previous GPA", 3.0),
    ("participation_score", "Participation (0-10)", 6.0),
    ("sleep_hours", "Avg Sleep (hrs)", 7.0),
    ("extracurricular_hours", "Extracurricular Hrs/Week", 4.0),
]


def main(page: ft.Page):
    page.title = "Smart Student Success Predictor — Teacher Dashboard"
    page.window.width = 1150
    page.window.height = 760
    page.padding = 20
    page.scroll = ft.ScrollMode.AUTO
    page.theme_mode = ft.ThemeMode.LIGHT
    page.theme = ft.Theme(color_scheme_seed=ft.Colors.INDIGO)

    roster = []  # list of dicts: student data + prediction + risk

    # ---------- input form ----------
    inputs = {}
    form_fields = []
    for key, label, default in FIELDS:
        tf = ft.TextField(
            label=label,
            value=str(default) if default is not None else "",
            width=230,
            dense=True,
        )
        inputs[key] = tf
        form_fields.append(tf)

    error_text = ft.Text("", color=ft.Colors.RED_600)

    # ---------- roster table ----------
    table = ft.DataTable(
        columns=[
            ft.DataColumn(ft.Text("Student")),
            ft.DataColumn(ft.Text("Predicted Grade")),
            ft.DataColumn(ft.Text("Risk Level")),
            ft.DataColumn(ft.Text("Top Recommendation")),
        ],
        rows=[],
        expand=True,
    )

    summary_row = ft.Row(spacing=16)

    def refresh_summary():
        summary_row.controls.clear()
        if roster:
            avg = sum(s["grade"] for s in roster) / len(roster)
            high_risk = sum(1 for s in roster if s["level"] == "High Risk")
            med_risk = sum(1 for s in roster if s["level"] == "Medium Risk")
            low_risk = sum(1 for s in roster if s["level"] == "Low Risk")
            summary_row.controls.extend([
                stat_card("Class Average", f"{avg:.1f}", ft.Colors.INDIGO),
                stat_card("Low Risk", str(low_risk), ft.Colors.GREEN),
                stat_card("Medium Risk", str(med_risk), ft.Colors.AMBER),
                stat_card("High Risk", str(high_risk), ft.Colors.RED),
            ])
        page.update()

    def stat_card(title, value, color):
        return ft.Container(
            content=ft.Column([
                ft.Text(title, size=12, color=ft.Colors.GREY_700),
                ft.Text(value, size=26, weight=ft.FontWeight.BOLD, color=color),
            ], spacing=2),
            bgcolor=ft.Colors.GREY_100,
            border_radius=10,
            padding=14,
            width=160,
        )

    def add_student(e):
        error_text.value = ""
        try:
            name = inputs["name"].value.strip() or f"Student {len(roster) + 1}"
            student = {
                "study_hours_per_week": float(inputs["study_hours_per_week"].value),
                "attendance_rate": float(inputs["attendance_rate"].value),
                "assignments_completed_pct": float(inputs["assignments_completed_pct"].value),
                "previous_gpa": float(inputs["previous_gpa"].value),
                "participation_score": float(inputs["participation_score"].value),
                "sleep_hours": float(inputs["sleep_hours"].value),
                "extracurricular_hours": float(inputs["extracurricular_hours"].value),
            }
        except ValueError:
            error_text.value = "Please enter valid numbers in every field."
            page.update()
            return

        try:
            grade = predict_grade(student)
            level = risk_level(grade)
            tips = recommendations(student, grade)
        except Exception as ex:
            error_text.value = f"Prediction failed: {ex}"
            page.update()
            return

        roster.append({"name": name, "grade": grade, "level": level, "tips": tips})

        table.rows.append(
            ft.DataRow(cells=[
                ft.DataCell(ft.Text(name)),
                ft.DataCell(ft.Text(f"{grade:.1f}")),
                ft.DataCell(ft.Container(
                    content=ft.Text(level, color=ft.Colors.WHITE, size=12, weight=ft.FontWeight.BOLD),
                    bgcolor=risk_color(level),
                    padding=ft.Padding.symmetric(horizontal=10, vertical=4),
                    border_radius=999,
                )),
                ft.DataCell(ft.Text(tips[0], size=12, width=380)),
            ])
        )
        inputs["name"].value = ""
        refresh_summary()
        page.update()

    def clear_roster(e):
        roster.clear()
        table.rows.clear()
        refresh_summary()
        page.update()

    add_btn = ft.Button("➕ Add Student & Predict", on_click=add_student, icon=ft.Icons.PERSON_ADD)
    clear_btn = ft.OutlinedButton("Clear Roster", on_click=clear_roster, icon=ft.Icons.DELETE_OUTLINE)

    m = model_metrics()
    metrics_text = ft.Text(
        f"Model: Neural Network  |  MAE: {m['mae']} pts  |  R²: {m['r2']}  |  Epochs: {m['epochs_trained']}",
        size=12, color=ft.Colors.GREY_600, italic=True,
    )

    page.add(
        ft.Text("Smart Student Success Predictor", size=26, weight=ft.FontWeight.BOLD),
        ft.Text("Teacher Dashboard — add students to predict outcomes and surface at-risk cases.",
                size=13, color=ft.Colors.GREY_700),
        ft.Divider(),
        ft.Text("Add Student", size=16, weight=ft.FontWeight.W_600),
        ft.Row(form_fields, wrap=True, spacing=10, run_spacing=10),
        ft.Row([add_btn, clear_btn], spacing=10),
        error_text,
        ft.Divider(),
        ft.Text("Class Summary", size=16, weight=ft.FontWeight.W_600),
        summary_row,
        ft.Divider(),
        ft.Text("Roster & Predictions", size=16, weight=ft.FontWeight.W_600),
        ft.Container(
            content=table,
            border=ft.Border.all(1, ft.Colors.GREY_300),
            border_radius=8,
            padding=10,
        ),
        metrics_text,
    )


if __name__ == "__main__":
    ft.run(main)
