
from flask import Flask, render_template, request, jsonify, send_file
from pathlib import Path
from datetime import datetime
import sqlite3
import joblib
import pandas as pd
from scipy.io import arff

from ml.predictor import (
    predict_disease,
    models_ready,
    MODEL_FILES
)
from ml.explainability import (
    explain_one,
    global_feature_importance
)
from utils.pdf_report import create_report


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "database" / "healthguard.db"

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-this-before-deployment"


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                patient_label TEXT,
                disease TEXT NOT NULL,
                prediction TEXT NOT NULL,
                probability REAL
            )
        """)


init_db()


def load_background_data(disease, features):

    if disease == "diabetes":
        df = pd.read_csv(
            BASE_DIR / "datasets" / "diabetes.csv"
        )

    elif disease == "heart":
        df = pd.read_csv(
            BASE_DIR / "datasets" / "heart.csv",
            header=None
        )

        if df.shape[1] != len(features) + 1:
            raise ValueError(
                "Heart dataset columns do not match model features."
            )

        df.columns = features + ["target"]

    elif disease == "kidney":
        data, metadata = arff.loadarff(
            BASE_DIR / "datasets" / "kidney_clean.arff"
        )

        df = pd.DataFrame(data)

        for column in df.select_dtypes(
            include=["object"]
        ).columns:

            df[column] = df[column].apply(
                lambda value: (
                    value.decode("utf-8")
                    if isinstance(value, bytes)
                    else value
                )
            )

    else:
        raise ValueError("Unknown disease model.")

    for column in df.select_dtypes(
        include=["object"]
    ).columns:

        df[column] = df[column].replace({
            "?": None,
            "": None
        })

    missing = [
        feature
        for feature in features
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            "Dataset missing features: " + ", ".join(missing)
        )

    return df[features].copy()


@app.route("/")
def home():
    return render_template(
        "index.html",
        model_status=models_ready()
    )


@app.route("/dashboard")
def dashboard():

    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("""
            SELECT created_at, patient_label, disease,
                   prediction, probability
            FROM predictions
            ORDER BY id DESC
            LIMIT 10
        """).fetchall()

    return render_template(
        "dashboard.html",
        rows=rows,
        model_status=models_ready()
    )


@app.route("/assessment")
def assessment():
    return render_template("assessment.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():

    payload = request.get_json(silent=True) or {}

    disease = str(
        payload.get("disease", "")
    ).strip().lower()

    inputs = payload.get("inputs", {})

    if not isinstance(inputs, dict):
        return jsonify({
            "error": "Invalid input data."
        }), 400

    try:
        result = predict_disease(
            disease,
            inputs
        )

    except (ValueError, TypeError) as exc:
        return jsonify({
            "error": str(exc)
        }), 400

    except Exception:
        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction could not be completed."
        }), 500

    # Individual SHAP explanation
    try:
        bundle = joblib.load(
            MODEL_FILES[disease]
        )

        explanations = explain_one(
            bundle,
            inputs
        )

        result["explanations"] = explanations[:5]

    except Exception:
        app.logger.exception(
            "Individual SHAP explanation failed"
        )

        result["explanations"] = []

    label = str(
        payload.get("patient_label", "Guest")
    )[:80]

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.execute("""
            INSERT INTO predictions
            (
                created_at,
                patient_label,
                disease,
                prediction,
                probability
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(
                timespec="seconds"
            ),
            label,
            result["disease"],
            result["prediction"],
            result["probability"]
        ))

        prediction_id = cursor.lastrowid

    return jsonify({
        "result": result,
        "prediction_id": prediction_id
    })


@app.route("/history")
def history():

    with sqlite3.connect(DB_PATH) as conn:

        rows = conn.execute("""
            SELECT id, created_at, patient_label,
                   disease, prediction, probability
            FROM predictions
            ORDER BY id DESC
            LIMIT 100
        """).fetchall()

    return render_template(
        "history.html",
        rows=rows
    )


@app.route("/report/<int:prediction_id>")
def report(prediction_id):

    with sqlite3.connect(DB_PATH) as conn:

        row = conn.execute("""
            SELECT id, created_at, patient_label,
                   disease, prediction, probability
            FROM predictions
            WHERE id = ?
        """, (prediction_id,)).fetchone()

    if not row:
        return "Report not found", 404

    output = create_report(row)

    return send_file(
        output,
        as_attachment=True,
        download_name=(
            f"healthguard-report-{prediction_id}.pdf"
        )
    )


@app.route("/explainability")
def explainability():

    importance_data = {}
    errors = {}

    for disease, model_path in MODEL_FILES.items():

        try:
            if not model_path.exists():
                raise FileNotFoundError(
                    "Trained model not found."
                )

            bundle = joblib.load(model_path)

            background = load_background_data(
                disease,
                bundle["features"]
            )

            importance_data[disease] = (
                global_feature_importance(
                    bundle,
                    background
                )[:10]
            )

        except Exception as exc:

            app.logger.exception(
                "Global SHAP failed for %s",
                disease
            )

            errors[disease] = str(exc)

    return render_template(
        "explainability.html",
        importance_data=importance_data,
        errors=errors
    )


if __name__ == "__main__":
    app.run(debug=True)
