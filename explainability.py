"""
explainability.py
-------------------
Model-agnostic explainable AI (XAI) layer used across all four
ensemble models. Since the platform uses stacking/voting ensembles
(which don't have a single native SHAP TreeExplainer path), this module
uses SHAP's generic Explainer with a permutation algorithm over a
background sample -- this works uniformly for classifiers (via
predict_proba) and regressors (via predict), regardless of the
underlying ensemble architecture.

Produces:
    - mean |SHAP value| feature importance ranking (global explanation)
    - a saved bar-chart PNG per model
    - a human-readable "why" explanation for one example prediction
      (local explanation), useful for a farmer-facing UI
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap


def compute_shap_importance(model, X_background, X_explain, feature_names,
                             task="classification", n_background=30, n_explain=50,
                             seed=42):
    rng = np.random.default_rng(seed)

    bg_idx = rng.choice(len(X_background), size=min(n_background, len(X_background)), replace=False)
    ex_idx = rng.choice(len(X_explain), size=min(n_explain, len(X_explain)), replace=False)
    background = X_background[bg_idx]
    explain_set = X_explain[ex_idx]

    if task == "classification":
        predict_fn = lambda x: model.predict_proba(x)
    else:
        predict_fn = lambda x: model.predict(x)

    masker = shap.maskers.Independent(background)
    explainer = shap.Explainer(predict_fn, masker, feature_names=feature_names)
    shap_values = explainer(explain_set)

    values = shap_values.values
    if task == "classification" and values.ndim == 3:
        # (n_samples, n_features, n_classes) -> mean abs across classes then samples
        importance = np.abs(values).mean(axis=(0, 2))
    else:
        importance = np.abs(values).mean(axis=0)

    ranking = sorted(zip(feature_names, importance), key=lambda t: t[1], reverse=True)
    return ranking, shap_values


def save_importance_plot(ranking, title, out_path, top_n=10):
    ranking = ranking[:top_n]
    names = [r[0] for r in ranking][::-1]
    scores = [r[1] for r in ranking][::-1]

    plt.figure(figsize=(7, 4.5))
    plt.barh(names, scores, color="#2E7D32")
    plt.xlabel("Mean |SHAP value|  (impact on model output)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def explain_single_prediction(ranking, top_n=4):
    """Turn a global ranking into a short natural-language explanation
    template usable in a farmer-facing report."""
    top_features = ranking[:top_n]
    parts = [f"{name} (impact score {score:.3f})" for name, score in top_features]
    return "Prediction driven mainly by: " + "; ".join(parts) + "."
