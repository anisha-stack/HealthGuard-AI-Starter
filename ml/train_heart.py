
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score

from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "heart.csv"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    df = pd.read_csv(DATA, header=None)

    if df.shape[1] != 14:
        raise ValueError(f"Expected 14 columns, found {df.shape[1]}")

    df.columns = FEATURES + ["target"]

    df = df.replace("?", float("nan"))

    for col in FEATURES + ["target"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["target"])

    X = df[FEATURES]
    y = (df["target"] > 0).astype(int)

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
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator)
        ])

        pipe.fit(X_train, y_train)

        predictions = pipe.predict(X_test)
        probabilities = pipe.predict_proba(X_test)[:, 1]

        print(f"\n{name}")
        print(classification_report(y_test, predictions))
        print("ROC-AUC:", roc_auc_score(y_test, probabilities))

        if name == "XGBoost":
            (ROOT / "models").mkdir(exist_ok=True)

            joblib.dump(
                {"model": pipe, "features": FEATURES},
                ROOT / "models" / "heart.joblib"
            )

    print("\nHeart Disease model saved successfully.")

if __name__ == "__main__":
    main()
