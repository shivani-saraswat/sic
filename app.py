import os
import re
from datetime import datetime
from io import StringIO

from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file, Response
from werkzeug.exceptions import HTTPException

from models import db, StudentRecord
from ml_model import predict_cgpa, get_model_score


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.secret_key = "change_this_secret_key"

# SQLite database config
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "students.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["ADMIN_PASSWORD"] = "admin123"  # simple demo password; move to env in production

db.init_app(app)


def calculate_attendance(total_classes: int, attended_classes: int) -> float:
    if total_classes <= 0:
        raise ValueError("Total classes must be greater than zero.")
    if attended_classes < 0 or attended_classes > total_classes:
        raise ValueError("Attended classes must be between 0 and total classes.")
    return round((attended_classes / total_classes) * 100, 2)


def calculate_lectures_needed_for_75(total_classes: int, attended_classes: int) -> int:
    """
    Solve (attended + x) / (total + x) >= 0.75 for x.
    x >= 3*total - 4*attended
    """
    import math

    required = 3 * total_classes - 4 * attended_classes
    if required <= 0:
        return 0
    return int(math.ceil(required))


def normalize_assignment_score_to_percent(score_out_of_10: float) -> float:
    if not (0 <= score_out_of_10 <= 10):
        raise ValueError("Assignment score must be between 0 and 10.")
    return round(score_out_of_10 * 10.0, 2)


def normalize_internal_avg_to_percent(avg_out_of_40: float) -> float:
    if not (0 <= avg_out_of_40 <= 40):
        raise ValueError("Average internal marks must be between 0 and 40.")
    return round(avg_out_of_40 * 2.5, 2)


def classify_performance(predicted_cgpa: float) -> str:
    if predicted_cgpa < 6:
        return "Low"
    elif 6 <= predicted_cgpa <= 8:
        return "Average"
    return "High"


def calculate_risk_score(
    attendance: float,
    assignment_avg: float,
    internal_marks: float,
    predicted_cgpa: float,
) -> float:
    # Risk Score =
    # (100 - attendance)*0.3 +
    # (100 - assignment_avg)*0.2 +
    # (100 - internal_marks)*0.2 +
    # ((10 - predicted_cgpa)*10)*0.3
    raw_score = (
        (100 - attendance) * 0.3
        + (100 - assignment_avg) * 0.2
        + (100 - internal_marks) * 0.2
        + ((10 - predicted_cgpa) * 10) * 0.3
    )
    # Clamp between 0 and 100
    return round(max(0, min(100, raw_score)), 2)


def generate_suggestions(
    attendance: float,
    assignment_avg: float,
    internal_marks: float,
    predicted_cgpa: float,
) -> list[str]:
    suggestions: list[str] = []

    if attendance < 75:
        suggestions.append(
            "Your attendance is below 75%. Prioritize attending upcoming lectures and avoid unnecessary absences."
        )
    if assignment_avg < 60:
        suggestions.append(
            "Your assignment performance is low. Focus on understanding assignment requirements and submit on time."
        )
    if internal_marks < 50:
        suggestions.append(
            "Internal assessment marks are low. Revise class notes regularly and practice previous year question papers."
        )
    if predicted_cgpa < 6:
        suggestions.append(
            "Overall predicted CGPA is low. Consider meeting your course mentor or academic counselor for a study plan."
        )

    if not suggestions:
        suggestions.append(
            "You are performing well across key areas. Maintain consistency and continue your current study habits."
        )

    return suggestions


@app.route("/", methods=["GET"])
def index():
    return render_template("home.html")


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        password = request.form.get("password", "")
        if password == app.config["ADMIN_PASSWORD"]:
            session["is_admin"] = True
            flash("Logged in as admin.", "success")
            return redirect(url_for("admin_analyzer"))
        flash("Invalid admin password.", "danger")
        return redirect(url_for("admin_login"))
    return render_template("admin_login.html")


def require_admin():
    if not session.get("is_admin"):
        flash("Admin access required.", "danger")
        return False
    return True


@app.route("/admin", methods=["GET"])
def admin_analyzer():
    if not require_admin():
        return redirect(url_for("admin_login"))
    return render_template("admin_dashboard.html")


@app.route("/admin/analyzer", methods=["GET"])
def admin_analyzer_form():
    if not require_admin():
        return redirect(url_for("admin_login"))
    return render_template("index.html")


@app.route("/admin/analyze", methods=["POST"])
def analyze():
    if not require_admin():
        return redirect(url_for("admin_login"))
    try:
        name = request.form.get("name", "").strip()
        enrollment_raw = request.form.get("enrollment_number", "").strip()
        total_classes_raw = request.form.get("total_classes", "").strip()
        attended_classes_raw = request.form.get("attended_classes", "").strip()
        assignment_score_raw = request.form.get("assignment_score", "").strip()
        avg_internal_marks_raw = request.form.get("avg_internal_marks", "").strip()
        previous_cgpa_raw = request.form.get("previous_cgpa", "").strip()

        if not name:
            raise ValueError("Name is required.")
        if not enrollment_raw:
            raise ValueError("Enrollment number is required.")

        enrollment_number = enrollment_raw.upper()
        if not re.fullmatch(r"SOE\d{3}", enrollment_number):
            raise ValueError("Enrollment number must be in the format SOE followed by 3 digits (e.g., SOE123).")

        # Convert numeric inputs with validation
        try:
            total_classes = int(total_classes_raw)
            attended_classes = int(attended_classes_raw)
            assignment_score = float(assignment_score_raw)
            avg_internal_marks = float(avg_internal_marks_raw)
            previous_cgpa = float(previous_cgpa_raw)
        except (TypeError, ValueError):
            raise ValueError("All numeric fields must contain valid numbers.")

        # Basic range checks
        if not (0 <= previous_cgpa <= 10):
            raise ValueError("Previous CGPA must be between 0 and 10.")

        attendance_percentage = calculate_attendance(total_classes, attended_classes)
        is_defaulter = attendance_percentage < 75

        # Convert to percentage format expected by the ML model
        assignment_avg = normalize_assignment_score_to_percent(assignment_score)
        internal_marks = normalize_internal_avg_to_percent(avg_internal_marks)

        lectures_needed = calculate_lectures_needed_for_75(total_classes, attended_classes)

        predicted_cgpa = predict_cgpa(
            attendance_percentage=attendance_percentage,
            assignment_avg=assignment_avg,
            internal_marks=internal_marks,
            previous_cgpa=previous_cgpa,
        )
        performance_category = classify_performance(predicted_cgpa)
        risk_score = calculate_risk_score(
            attendance=attendance_percentage,
            assignment_avg=assignment_avg,
            internal_marks=internal_marks,
            predicted_cgpa=predicted_cgpa,
        )
        suggestions = generate_suggestions(
            attendance=attendance_percentage,
            assignment_avg=assignment_avg,
            internal_marks=internal_marks,
            predicted_cgpa=predicted_cgpa,
        )

        # Upsert by enrollment_number: if exists, update; otherwise create
        existing = StudentRecord.query.filter_by(enrollment_number=enrollment_number).first()
        if existing:
            # Keep existing name and enrollment number as requested, update other fields
            existing.total_classes = total_classes
            existing.attended_classes = attended_classes
            existing.attendance_percentage = attendance_percentage
            existing.assignment_avg = assignment_avg
            existing.internal_marks = internal_marks
            existing.previous_cgpa = previous_cgpa
            existing.predicted_cgpa = predicted_cgpa
            existing.performance_category = performance_category
            existing.risk_score = risk_score
            existing.is_defaulter = is_defaulter
            existing.lectures_needed = lectures_needed
            existing.created_at = datetime.utcnow()

            record = existing
        else:
            record = StudentRecord(
                enrollment_number=enrollment_number,
                name=name,
                total_classes=total_classes,
                attended_classes=attended_classes,
                attendance_percentage=attendance_percentage,
                assignment_avg=assignment_avg,
                internal_marks=internal_marks,
                previous_cgpa=previous_cgpa,
                predicted_cgpa=predicted_cgpa,
                performance_category=performance_category,
                risk_score=risk_score,
                is_defaulter=is_defaulter,
                lectures_needed=lectures_needed,
                created_at=datetime.utcnow(),
            )
            db.session.add(record)

        db.session.commit()

        return render_template(
            "dashboard.html",
            name=record.name,
            enrollment_number=enrollment_number,
            total_classes=total_classes,
            attended_classes=attended_classes,
            assignment_score=assignment_score,
            avg_internal_marks=avg_internal_marks,
            assignment_avg=assignment_avg,
            internal_marks=internal_marks,
            previous_cgpa=previous_cgpa,
            attendance_percentage=attendance_percentage,
            is_defaulter=is_defaulter,
            lectures_needed=lectures_needed,
            predicted_cgpa=predicted_cgpa,
            performance_category=performance_category,
            risk_score=risk_score,
            suggestions=suggestions,
            model_score=get_model_score(),
        )
    except ValueError as ve:
        flash(str(ve), "danger")
        return redirect(url_for("admin_analyzer"))
    except Exception as ex:
        # Generic error handler for unexpected issues
        flash("An unexpected error occurred. Please try again.", "danger")
        app.logger.exception("Error during analysis: %s", ex)
        return redirect(url_for("admin_analyzer"))


@app.route("/admin/export", methods=["GET"])
def admin_export():
    if not require_admin():
        return redirect(url_for("admin_login"))

    # Render database contents in browser as an HTML table
    records = StudentRecord.query.order_by(StudentRecord.id).all()
    return render_template("admin_data.html", records=records)


@app.route("/admin/export/csv", methods=["GET"])
def admin_export_csv():
    if not require_admin():
        return redirect(url_for("admin_login"))

    # Export student_records as CSV (Excel-readable)
    output = StringIO()
    from csv import writer

    w = writer(output)
    # Header
    w.writerow(
        [
            "id",
            "enrollment_number",
            "name",
            "total_classes",
            "attended_classes",
            "attendance_percentage",
            "assignment_avg",
            "internal_marks",
            "previous_cgpa",
            "predicted_cgpa",
            "performance_category",
            "risk_score",
            "is_defaulter",
            "lectures_needed",
            "created_at",
        ]
    )
    # Rows
    for r in StudentRecord.query.order_by(StudentRecord.id).all():
        w.writerow(
            [
                r.id,
                r.enrollment_number,
                r.name,
                r.total_classes,
                r.attended_classes,
                r.attendance_percentage,
                r.assignment_avg,
                r.internal_marks,
                r.previous_cgpa,
                r.predicted_cgpa,
                r.performance_category,
                r.risk_score,
                int(r.is_defaulter),
                r.lectures_needed,
                r.created_at.isoformat(sep=" "),
            ]
        )

    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=student_records.csv"
        },
    )


@app.route("/student", methods=["GET", "POST"])
def student_view():
    if request.method == "POST":
        enrollment_raw = request.form.get("enrollment_number", "").strip()
        if not enrollment_raw:
            flash("Enrollment number is required.", "danger")
            return redirect(url_for("student_view"))

        enrollment_number = enrollment_raw.upper()
        if not re.fullmatch(r"SOE\d{3}", enrollment_number):
            flash("Enrollment number must be in the format SOE followed by 3 digits (e.g., SOE123).", "danger")
            return redirect(url_for("student_view"))

        record = StudentRecord.query.filter_by(enrollment_number=enrollment_number).first()
        if not record:
            flash("No record found for the provided enrollment number.", "warning")
            return redirect(url_for("student_view"))

        # Reuse dashboard for read-only student view
        suggestions = generate_suggestions(
            attendance=record.attendance_percentage,
            assignment_avg=record.assignment_avg,
            internal_marks=record.internal_marks,
            predicted_cgpa=record.predicted_cgpa,
        )

        return render_template(
            "dashboard.html",
            name=record.name,
            enrollment_number=record.enrollment_number,
            total_classes=record.total_classes,
            attended_classes=record.attended_classes,
            assignment_score=None,
            avg_internal_marks=None,
            assignment_avg=record.assignment_avg,
            internal_marks=record.internal_marks,
            previous_cgpa=record.previous_cgpa,
            attendance_percentage=record.attendance_percentage,
            is_defaulter=record.is_defaulter,
            lectures_needed=record.lectures_needed,
            predicted_cgpa=record.predicted_cgpa,
            performance_category=record.performance_category,
            risk_score=record.risk_score,
            suggestions=suggestions,
            model_score=get_model_score(),
        )

    return render_template("student_view.html")


@app.errorhandler(HTTPException)
def handle_http_exception(e: HTTPException):
    return render_template("error.html", error=e), e.code


@app.errorhandler(Exception)
def handle_generic_exception(e: Exception):
    app.logger.exception("Unhandled exception: %s", e)
    return render_template("error.html", error=e), 500


if __name__ == "__main__":
    # Ensure database tables exist before the app starts
    with app.app_context():
        db.create_all()
    # Model training happens on import of ml_model
    app.run(debug=True)

