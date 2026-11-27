
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "kidney_clean.arff"
MODEL_DIR = ROOT / "models"

NUMERIC_FEATURES = [
    "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"
]

CATEGORICAL_FEATURES = [
    "rbc", "pc", "pcc", "ba", "htn", "dm",
    "cad", "appet", "pe", "ane"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    from scipy.io import arff

    raw_data, _ = arff.loadarff(DATA)
    df = pd.DataFrame(raw_data)

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(
            lambda value: value.decode("utf-8").strip()
            if isinstance(value, bytes) else value
        )

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace("?", float("nan"))
    df = df.dropna(subset=["class"])

    X = df[FEATURES]
    y = (df["class"].str.strip().str.lower() == "ckd").astype(int)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = [
        ("RandomForest", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42
        )),
        ("XGBoost", XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42
        ))
    ]

    for name, estimator in models:
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        print(f"\n{name}")
        print(classification_report(y_test, predictions))
        print("ROC-AUC:", roc_auc_score(y_test, probabilities))

        if name == "XGBoost":
            MODEL_DIR.mkdir(exist_ok=True)
            joblib.dump(
                {"model": pipeline, "features": FEATURES},
                MODEL_DIR / "kidney.joblib"
            )

    print("\nCKD model saved successfully.")


if __name__ == "__main__":
    main()
