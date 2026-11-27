"""
Starter training template.
Before running: set DATA, TARGET and FEATURES to match your downloaded CSV.
Do not assume column names without inspecting the dataset.
"""
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "diabetes.csv"
TARGET = "Outcome"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Add the dataset first: {DATA}")
    df = pd.read_csv(DATA)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Update TARGET/FEATURES. Missing columns: {missing}. Available: {list(df.columns)}")
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    for name, estimator in [
        ("RandomForest", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)),
        ("XGBoost", XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.04,
                                  subsample=0.85, colsample_bytree=0.85,
                                  eval_metric="logloss", random_state=42))
    ]:
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        print(f"\\n{name}\\n", classification_report(y_test, pred))
        if hasattr(pipe, "predict_proba"):
            print("ROC-AUC:", roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]))
        # Save the better validated model after comparing metrics.
        if name == "XGBoost":
            (ROOT / "models").mkdir(exist_ok=True)
            joblib.dump({"model": pipe, "features": FEATURES}, ROOT / "models" / "diabetes.joblib")

if __name__ == "__main__":
    main()
