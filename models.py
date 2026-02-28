from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class StudentRecord(db.Model):
    __tablename__ = "student_records"

    id = db.Column(db.Integer, primary_key=True)
    enrollment_number = db.Column(db.String(16), unique=True, nullable=False)
    name = db.Column(db.String(128), nullable=False)

    total_classes = db.Column(db.Integer, nullable=False)
    attended_classes = db.Column(db.Integer, nullable=False)
    attendance_percentage = db.Column(db.Float, nullable=False)

    assignment_avg = db.Column(db.Float, nullable=False)
    internal_marks = db.Column(db.Float, nullable=False)
    previous_cgpa = db.Column(db.Float, nullable=False)

    predicted_cgpa = db.Column(db.Float, nullable=False)
    performance_category = db.Column(db.String(32), nullable=False)
    risk_score = db.Column(db.Float, nullable=False)
    is_defaulter = db.Column(db.Boolean, nullable=False, default=False)
    lectures_needed = db.Column(db.Integer, nullable=False, default=0)

    created_at = db.Column(db.DateTime, nullable=False)

    def __repr__(self) -> str:
        return f"<StudentRecord {self.id} - {self.name}>"

