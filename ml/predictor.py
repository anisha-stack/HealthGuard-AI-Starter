
from pathlib import Path
import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"

MODEL_FILES = {
    "diabetes": MODEL_DIR / "diabetes.joblib",
    "heart": MODEL_DIR / "heart.joblib",
    "kidney": MODEL_DIR / "kidney.joblib",
}

DISEASE_NAMES = {
    "diabetes": "Diabetes",
    "heart": "Heart Disease",
    "kidney": "Chronic Kidney Disease",
}


def models_ready():
    return {
        name: path.exists()
        for name, path in MODEL_FILES.items()
    }


def predict_disease(disease, payload):
    if disease not in MODEL_FILES:
        raise ValueError("Invalid disease selected.")

    path = MODEL_FILES[disease]

    if not path.exists():
        raise ValueError(f"{DISEASE_NAMES[disease]} model is not available.")

    bundle = joblib.load(path)
    model = bundle["model"]
    features = bundle["features"]

    missing = [feature for feature in features if feature not in payload]

    if missing:
        raise ValueError(
            "Missing inputs: " + ", ".join(missing)
        )

    input_data = {}

    for feature in features:
        value = payload[feature]

        if value is None or str(value).strip() == "":
            raise ValueError(f"{feature} is required.")

        if disease == "kidney" and feature in [
            "rbc", "pc", "pcc", "ba", "htn",
            "dm", "cad", "appet", "pe", "ane"
        ]:
            input_data[feature] = str(value).strip().lower()
        else:
            try:
                input_data[feature] = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{feature} must be numeric.")

    vector = pd.DataFrame([input_data], columns=features)

    prediction = int(model.predict(vector)[0])

    probability = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vector)[0]
        classes = list(model.classes_)

        if 1 in classes:
            probability = float(probabilities[classes.index(1)])

    positive = prediction == 1

    return {
        "disease": DISEASE_NAMES[disease],
        "prediction": (
            "Higher model-estimated risk"
            if positive else "Lower model-estimated risk"
        ),
        "class": prediction,
        "probability": probability,
        "features_used": features,
        "disclaimer": (
            "Educational model estimate only. "
            "Not a medical diagnosis."
        )
    }
