# HealthGuard AI

Explainable Machine Learning Framework for Early Prediction of Multiple Chronic Diseases.

## Stack
- Frontend: HTML, CSS, JavaScript
- Backend: Python + Flask
- ML: Random Forest + XGBoost
- Explainability: SHAP
- Database: SQLite
- Reports: PDF (ReportLab)

## Important
This is a project scaffold. It does not contain clinical datasets or pre-trained models.
Download the datasets from their original sources, inspect their columns, and train models before enabling predictions. The app intentionally refuses to invent predictions when models are unavailable.

## Setup (Windows PowerShell)
```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## Dataset sources
- Diabetes: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- Heart disease: https://archive.ics.uci.edu/dataset/45/heart+disease
- Chronic kidney disease: https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease

Place downloaded CSV files in `datasets/`. Dataset schemas differ; inspect and map their columns in the corresponding training script before training.

## Model training
The `ml/train_*.py` files are starter templates. They require you to set the correct target column and feature list for the dataset you download. Do not train on identifiers or target leakage columns. Evaluate with a stratified holdout split and report sensitivity, specificity, precision, recall, F1 and ROC-AUC where appropriate.

Save trained model bundles into `models/` using joblib. The predictor expects:
- `models/diabetes.joblib`
- `models/heart.joblib`
- `models/kidney.joblib`

Each bundle must contain `model`, `features`, and optionally `explainer`.

## Safety
Predictions are educational research outputs, not diagnosis or treatment advice. Dataset performance may not generalize to other populations. Do not enter identifiable patient information. Do not deploy for clinical use.
