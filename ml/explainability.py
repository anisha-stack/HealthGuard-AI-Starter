
import shap
import pandas as pd
import numpy as np


def _prepare_data(bundle, rows):
    pipeline = bundle["model"]
    features = bundle["features"]

    if isinstance(rows, dict):
        rows = pd.DataFrame([rows], columns=features)
    elif not isinstance(rows, pd.DataFrame):
        rows = pd.DataFrame(rows, columns=features)

    rows = rows[features].copy()

    if hasattr(pipeline, "named_steps"):
        steps = pipeline.named_steps
        classifier = steps["model"]

        if "preprocessor" in steps:
            transformed = steps["preprocessor"].transform(rows)
            feature_names = steps["preprocessor"].get_feature_names_out()
        elif "imputer" in steps:
            transformed = steps["imputer"].transform(rows)
            feature_names = features
        else:
            transformed = rows
            feature_names = features
    else:
        classifier = pipeline
        transformed = rows
        feature_names = features

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    return classifier, np.asarray(transformed), feature_names


def _get_positive_class_values(shap_values):
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])

    values = np.asarray(shap_values)

    if values.ndim == 3:
        return values[:, :, 1]

    return values


def explain_one(bundle, row):
    """SHAP contributions for one individual prediction."""

    classifier, transformed, feature_names = _prepare_data(bundle, row)

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(transformed)

    contributions = _get_positive_class_values(shap_values)[0]

    results = [
        {
            "feature": str(name),
            "impact": float(value)
        }
        for name, value in zip(feature_names, contributions)
    ]

    results.sort(
        key=lambda item: abs(item["impact"]),
        reverse=True
    )

    return results


def global_feature_importance(bundle, background, max_rows=120):
    """Mean absolute SHAP importance across representative dataset rows."""

    if len(background) > max_rows:
        background = background.sample(
            n=max_rows,
            random_state=42
        )

    classifier, transformed, feature_names = _prepare_data(
        bundle,
        background
    )

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(transformed)

    contributions = _get_positive_class_values(shap_values)

    importance_values = np.abs(contributions).mean(axis=0)

    results = [
        {
            "feature": str(name),
            "importance": float(value)
        }
        for name, value in zip(feature_names, importance_values)
    ]

    results.sort(
        key=lambda item: item["importance"],
        reverse=True
    )

    return results
