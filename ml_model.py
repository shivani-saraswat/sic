import os
from typing import Tuple, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "ml_model.pkl")

MODEL: Optional[LinearRegression] = None
MODEL_SCORE: Optional[float] = None


def generate_synthetic_dataset(
    n_samples: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    attendance_percentage = rng.uniform(50, 100, n_samples)
    assignment_avg = rng.uniform(40, 100, n_samples)
    internal_marks = rng.uniform(30, 100, n_samples)
    previous_cgpa = rng.uniform(5.0, 9.5, n_samples)

    # Base CGPA from weighted formula
    cgpa_base = (
        attendance_percentage * 0.02
        + assignment_avg * 0.015
        + internal_marks * 0.02
        + previous_cgpa * 0.5
    )

    # Add small Gaussian noise
    noise = rng.normal(loc=0, scale=0.3, size=n_samples)
    cgpa = cgpa_base + noise

    # Ensure realistic CGPA range [0, 10]
    cgpa = np.clip(cgpa, 0, 10)

    df = pd.DataFrame(
        {
            "attendance_percentage": np.round(attendance_percentage, 2),
            "assignment_avg": np.round(assignment_avg, 2),
            "internal_marks": np.round(internal_marks, 2),
            "previous_cgpa": np.round(previous_cgpa, 2),
            "cgpa": np.round(cgpa, 2),
        }
    )
    return df


def ensure_dataset_exists() -> pd.DataFrame:
    if not os.path.exists(DATASET_PATH):
        os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
        df = generate_synthetic_dataset()
        df.to_csv(DATASET_PATH, index=False)
        print(f"[INFO] Synthetic dataset generated at {DATASET_PATH}")
    else:
        df = pd.read_csv(DATASET_PATH)
        print(f"[INFO] Existing dataset loaded from {DATASET_PATH}")
    return df


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def load_training_dataframe() -> pd.DataFrame:
    """
    Returns a dataframe with the exact schema required for training:
      - attendance_percentage
      - assignment_avg
      - internal_marks
      - previous_cgpa
      - cgpa

    Supports:
    - The synthetic dataset schema created by this project
    - The user's academic dataset schema (Student_ID, Attendance (%), internal tests out of 40,
      assignment score out of 10, Previous_CGPA, CGPA, etc.)
    """
    df = ensure_dataset_exists()

    expected_cols = {
        "attendance_percentage",
        "assignment_avg",
        "internal_marks",
        "previous_cgpa",
        "cgpa",
    }
    if expected_cols.issubset(set(df.columns)):
        training_df = df[list(expected_cols)].copy()
        return training_df.dropna()

    # Attempt to map from the provided academic dataset format
    if "Attendance (%)" in df.columns and "Previous_CGPA" in df.columns and "CGPA" in df.columns:
        attendance = _to_numeric(df["Attendance (%)"])

        # Prefer provided average internal marks out of 40; else compute from two tests
        if "Average_Internal_Marks (out of 40)" in df.columns:
            avg_internal_40 = _to_numeric(df["Average_Internal_Marks (out of 40)"])
        elif "Internal Test 1 (out of 40)" in df.columns and "Internal Test 2 (out of 40)" in df.columns:
            t1 = _to_numeric(df["Internal Test 1 (out of 40)"])
            t2 = _to_numeric(df["Internal Test 2 (out of 40)"])
            avg_internal_40 = (t1 + t2) / 2.0
        else:
            raise ValueError(
                "dataset.csv schema not recognized: missing internal marks columns."
            )

        # Convert internal marks out of 40 to percentage out of 100
        internal_marks_pct = avg_internal_40 * 2.5

        # Convert assignment score out of 10 to percentage out of 100
        if "Assignment Score (out of 10)" in df.columns:
            assignment_pct = _to_numeric(df["Assignment Score (out of 10)"]) * 10.0
        else:
            raise ValueError(
                "dataset.csv schema not recognized: missing 'Assignment Score (out of 10)'."
            )

        previous_cgpa = _to_numeric(df["Previous_CGPA"])
        cgpa = _to_numeric(df["CGPA"])

        training_df = pd.DataFrame(
            {
                "attendance_percentage": attendance,
                "assignment_avg": assignment_pct,
                "internal_marks": internal_marks_pct,
                "previous_cgpa": previous_cgpa,
                "cgpa": cgpa,
            }
        )

        training_df = training_df.dropna()
        return training_df

    raise ValueError(
        "dataset.csv schema not recognized. Provide either the project's synthetic dataset columns "
        "or the academic dataset columns (Attendance (%), Assignment Score (out of 10), Previous_CGPA, CGPA...)."
    )


def train_and_save_model() -> Tuple[LinearRegression, float]:
    df = load_training_dataframe()

    feature_cols = ["attendance_percentage", "assignment_avg", "internal_marks", "previous_cgpa"]
    target_col = "cgpa"

    X = df[feature_cols].values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    score = r2_score(y_test, y_pred)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("[INFO] Linear Regression model trained.")
    print(f"[INFO] R² score on test set: {score:.4f}")
    print(f"[INFO] Model saved to {MODEL_PATH}")

    return model, float(score)


def load_or_train_model() -> Tuple[LinearRegression, float]:
    dataset_exists = os.path.exists(DATASET_PATH)
    model_exists = os.path.exists(MODEL_PATH)

    # If dataset changed after model was created, retrain automatically
    if dataset_exists and model_exists:
        if os.path.getmtime(DATASET_PATH) > os.path.getmtime(MODEL_PATH):
            print("[INFO] Dataset updated since last model save. Retraining model...")
            return train_and_save_model()

    if model_exists:
        model = joblib.load(MODEL_PATH)
        print(f"[INFO] Loaded existing model from {MODEL_PATH}")

        # Recompute score for transparency (optional)
        df = load_training_dataframe()
        feature_cols = ["attendance_percentage", "assignment_avg", "internal_marks", "previous_cgpa"]
        target_col = "cgpa"
        X = df[feature_cols].values
        y = df[target_col].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        y_pred = model.predict(X_test)
        score = r2_score(y_test, y_pred)
        print(f"[INFO] R² score on test set (recomputed): {score:.4f}")
        return model, float(score)

    return train_and_save_model()


def predict_cgpa(
    attendance_percentage: float,
    assignment_avg: float,
    internal_marks: float,
    previous_cgpa: float,
) -> float:
    if MODEL is None:
        raise RuntimeError("Model is not loaded.")
    features = np.array(
        [[attendance_percentage, assignment_avg, internal_marks, previous_cgpa]],
        dtype=float,
    )
    prediction = MODEL.predict(features)[0]
    # Ensure within bound [0, 10]
    return float(round(max(0, min(10, prediction)), 2))


def get_model_score() -> Optional[float]:
    return MODEL_SCORE


# Initialize model on import
MODEL, MODEL_SCORE = load_or_train_model()

