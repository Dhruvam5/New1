"""
main.py
========
End-to-end AI-powered Agricultural Intelligence Platform
----------------------------------------------------------
Fuses satellite imagery indices, weather data, soil lab data and IoT
field-sensor data through four ensemble-ML modules:

    1. Crop Recommendation      (stacked classifier)
    2. Crop Health Monitoring   (voting classifier)
    3. Yield Prediction         (stacked regressor)
    4. Agricultural Risk Assess.(voting classifier)

Each module is trained, cross-validated, evaluated on a held-out test
set, and explained with SHAP (explainable AI). Results and SHAP plots
are written to ./outputs/.

Run:
    python3 main.py
"""

import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from src import data_simulator as sim
from src import crop_recommendation as crop_rec
from src import health_monitoring as health
from src import yield_prediction as yieldp
from src import risk_assessment as risk
from src import explainability as xai

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def run_crop_recommendation(results):
    section("MODULE 1: CROP RECOMMENDATION  (Stacked Ensemble Classifier)")
    df = sim.generate_crop_recommendation_data()
    t0 = time.time()
    metrics, art = crop_rec.train_and_evaluate(df)
    elapsed = time.time() - t0

    print(f"Samples: {len(df)}  |  Classes: {df['label'].nunique()}  |  Train time: {elapsed:.1f}s")
    print(f"5-fold CV F1(macro):  {metrics['cv_f1_macro_mean']:.4f} +/- {metrics['cv_f1_macro_std']:.4f}")
    print(f"Held-out Accuracy:    {metrics['test_accuracy']:.4f}")
    print(f"Held-out F1 (macro):  {metrics['test_f1_macro']:.4f}")
    print(metrics["report"])

    ranking, _ = xai.compute_shap_importance(
        art["model"], art["X_test"], art["X_test"], art["feature_names"], task="classification"
    )
    xai.save_importance_plot(ranking, "Crop Recommendation — Feature Importance (SHAP)",
                              OUT_DIR / "shap_crop_recommendation.png")
    print("Top drivers:", xai.explain_single_prediction(ranking))

    results["crop_recommendation"] = {
        "cv_f1_macro_mean": metrics["cv_f1_macro_mean"],
        "test_accuracy": metrics["test_accuracy"],
        "test_f1_macro": metrics["test_f1_macro"],
        "shap_ranking": [(n, float(s)) for n, s in ranking],
        "train_seconds": elapsed,
    }


def run_health_monitoring(results):
    section("MODULE 2: CROP HEALTH MONITORING  (Voting Ensemble Classifier)")
    df = sim.generate_health_monitoring_data()
    t0 = time.time()
    metrics, art = health.train_and_evaluate(df)
    elapsed = time.time() - t0

    print(f"Samples: {len(df)}  |  Classes: {df['health_status'].nunique()}  |  Train time: {elapsed:.1f}s")
    print(f"5-fold CV F1(macro):  {metrics['cv_f1_macro_mean']:.4f} +/- {metrics['cv_f1_macro_std']:.4f}")
    print(f"Held-out Accuracy:    {metrics['test_accuracy']:.4f}")
    print(f"Held-out F1 (macro):  {metrics['test_f1_macro']:.4f}")
    print(metrics["report"])

    ranking, _ = xai.compute_shap_importance(
        art["model"], art["X_test"], art["X_test"], art["feature_names"], task="classification"
    )
    xai.save_importance_plot(ranking, "Crop Health Monitoring — Feature Importance (SHAP)",
                              OUT_DIR / "shap_health_monitoring.png")
    print("Top drivers:", xai.explain_single_prediction(ranking))

    results["health_monitoring"] = {
        "cv_f1_macro_mean": metrics["cv_f1_macro_mean"],
        "test_accuracy": metrics["test_accuracy"],
        "test_f1_macro": metrics["test_f1_macro"],
        "shap_ranking": [(n, float(s)) for n, s in ranking],
        "train_seconds": elapsed,
    }


def run_yield_prediction(results):
    section("MODULE 3: YIELD PREDICTION  (Stacked Ensemble Regressor)")
    df = sim.generate_yield_prediction_data()
    t0 = time.time()
    metrics, art = yieldp.train_and_evaluate(df)
    elapsed = time.time() - t0

    print(f"Samples: {len(df)}  |  Train time: {elapsed:.1f}s")
    print(f"5-fold CV R^2:        {metrics['cv_r2_mean']:.4f} +/- {metrics['cv_r2_std']:.4f}")
    print(f"Held-out R^2:         {metrics['test_r2']:.4f}")
    print(f"Held-out MAE:         {metrics['test_mae']:.3f} tons/ha")
    print(f"Held-out RMSE:        {metrics['test_rmse']:.3f} tons/ha")
    print(f"Held-out MAPE:        {metrics['test_mape_pct']:.2f}%")

    ranking, _ = xai.compute_shap_importance(
        art["model"], art["X_test"], art["X_test"], art["feature_names"], task="regression"
    )
    xai.save_importance_plot(ranking, "Yield Prediction — Feature Importance (SHAP)",
                              OUT_DIR / "shap_yield_prediction.png")
    print("Top drivers:", xai.explain_single_prediction(ranking))

    results["yield_prediction"] = {
        "cv_r2_mean": metrics["cv_r2_mean"],
        "test_r2": metrics["test_r2"],
        "test_mae": metrics["test_mae"],
        "test_rmse": metrics["test_rmse"],
        "test_mape_pct": metrics["test_mape_pct"],
        "shap_ranking": [(n, float(s)) for n, s in ranking],
        "train_seconds": elapsed,
    }


def run_risk_assessment(results):
    section("MODULE 4: AGRICULTURAL RISK ASSESSMENT  (Voting Ensemble Classifier)")
    df = sim.generate_risk_assessment_data()
    t0 = time.time()
    metrics, art = risk.train_and_evaluate(df)
    elapsed = time.time() - t0

    print(f"Samples: {len(df)}  |  Classes: {df['risk_class'].nunique()}  |  Train time: {elapsed:.1f}s")
    print(f"5-fold CV F1(macro):  {metrics['cv_f1_macro_mean']:.4f} +/- {metrics['cv_f1_macro_std']:.4f}")
    print(f"Held-out Accuracy:    {metrics['test_accuracy']:.4f}")
    print(f"Held-out F1 (macro):  {metrics['test_f1_macro']:.4f}")
    print(metrics["report"])

    ranking, _ = xai.compute_shap_importance(
        art["model"], art["X_test"], art["X_test"], art["feature_names"], task="classification"
    )
    xai.save_importance_plot(ranking, "Risk Assessment — Feature Importance (SHAP)",
                              OUT_DIR / "shap_risk_assessment.png")
    print("Top drivers:", xai.explain_single_prediction(ranking))

    results["risk_assessment"] = {
        "cv_f1_macro_mean": metrics["cv_f1_macro_mean"],
        "test_accuracy": metrics["test_accuracy"],
        "test_f1_macro": metrics["test_f1_macro"],
        "shap_ranking": [(n, float(s)) for n, s in ranking],
        "train_seconds": elapsed,
    }


def main():
    t_start = time.time()
    results = {}

    run_crop_recommendation(results)
    run_health_monitoring(results)
    run_yield_prediction(results)
    run_risk_assessment(results)

    section("PIPELINE SUMMARY")
    total_time = time.time() - t_start
    print(f"Total pipeline runtime: {total_time:.1f}s")
    print(json.dumps(
        {k: {kk: vv for kk, vv in v.items() if kk != "shap_ranking"} for k, v in results.items()},
        indent=2,
    ))

    with open(OUT_DIR / "results_summary.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAll metrics saved to {OUT_DIR/'results_summary.json'}")
    print(f"SHAP explanation plots saved to {OUT_DIR}/shap_*.png")


if __name__ == "__main__":
    main()
