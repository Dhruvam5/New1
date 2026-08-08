# AI-Powered Agricultural Intelligence Platform

An end-to-end platform that fuses **satellite imagery indices, weather
data, soil lab data, and IoT field sensors** through four ensemble-ML
modules, each with built-in **explainable AI (SHAP)**.

```
agri_platform/
├── main.py                       # runs the full pipeline end-to-end
├── requirements.txt
├── src/
│   ├── data_simulator.py         # multi-source data fusion (satellite+weather+soil+IoT)
│   ├── crop_recommendation.py    # Module 1: stacked classifier
│   ├── health_monitoring.py      # Module 2: voting classifier
│   ├── yield_prediction.py       # Module 3: stacked regressor
│   ├── risk_assessment.py        # Module 4: voting classifier
│   └── explainability.py         # model-agnostic SHAP wrapper
└── outputs/
    ├── results_summary.json
    └── shap_*.png                # feature-importance charts per module
```

## Architecture

| Module | Data fused | Model | Task |
|---|---|---|---|
| **1. Crop Recommendation** | Soil N-P-K, pH, temperature, humidity, rainfall | Stacking (RF + ExtraTrees + XGBoost + LightGBM → Logistic Regression) | 10-class classification |
| **2. Crop Health Monitoring** | Satellite NDVI/EVI/soil-moisture + IoT soil probe, canopy temp, leaf wetness, chlorophyll | Soft-Voting (RF + XGBoost + LightGBM) | 4-class classification |
| **3. Yield Prediction** | Satellite NDVI, weather, soil carbon/pH, nitrogen, irrigation, pest pressure | Stacking (RF + XGBoost + LightGBM → Ridge) | Regression (tons/ha) |
| **4. Risk Assessment** | Rainfall/soil-moisture deficits, temperature anomaly, NDVI trend, pest pressure, volatility | Soft-Voting (RF + XGBoost + LightGBM, class-balanced) | 4-class classification |

Every module is trained with k-fold cross-validation, evaluated on a
held-out test split, and explained with **SHAP** (`shap.Explainer` with
an independent-features permutation masker — chosen because it works
uniformly across stacking/voting ensembles regardless of the base
learners inside them). SHAP produces both a global feature-importance
ranking (saved as a PNG bar chart per module) and a template for
per-prediction natural-language explanations suitable for a
farmer-facing report ("Prediction driven mainly by: NDVI, rainfall...").

## Results (synthetic benchmark data, held-out test set)

| Module | Metric | Score |
|---|---|---|
| Crop Recommendation | Accuracy / F1 (macro) | **91.4% / 0.913** |
| Crop Health Monitoring | Accuracy / F1 (macro) | **81.6% / 0.798** |
| Yield Prediction | R² / MAE / MAPE | **0.991 / 0.96 t/ha / 8.2%** |
| Risk Assessment | Accuracy / F1 (macro) | **82.0% / 0.814** |

Full classification reports and SHAP rankings are written to
`outputs/results_summary.json` after each run.

## Data note

`data_simulator.py` generates **synthetic but class-conditional**
data standing in for satellite, weather, soil, and IoT feeds, since no
live data source is connected in this environment. The generation
logic encodes realistic agronomic relationships (e.g., NDVI decline →
health stress, rainfall deficit + rising temperature → drought risk)
with injected noise, so model performance reflects a plausible
production system rather than an inflated toy result. **To go to
production**, swap `data_simulator.py` for real ingestion:
- Satellite: Sentinel-2 / Landsat via Google Earth Engine or Sentinel Hub → compute NDVI/EVI per field polygon
- Weather: a provider such as OpenWeatherMap, NASA POWER, or a national meteorological API
- Soil: lab test CSVs or a soil API (e.g., SoilGrids)
- IoT: MQTT/HTTP ingestion from field sensor gateways into a time-series store

The four training modules (`crop_recommendation.py`, `health_monitoring.py`,
`yield_prediction.py`, `risk_assessment.py`) are agnostic to where the
dataframe comes from — only `data_simulator.py` needs replacing.

## Running it

```bash
pip install -r requirements.txt
python3 main.py
```

Runtime is ~2 minutes on a standard CPU (no GPU required). Outputs
(metrics JSON + SHAP charts) are written to `outputs/`.

## Extending

- **Hyperparameter tuning**: swap the fixed hyperparameters for
  `RandomizedSearchCV` / `Optuna` once real data is in place.
- **Time-series yield forecasting**: replace the single-snapshot
  regressor with an LSTM/temporal-fusion model fed by a season-long
  NDVI time series.
- **Serving**: wrap each `train_and_evaluate` model in a FastAPI
  endpoint; SHAP explanations can be computed at inference time for a
  single field record using the same `explainability.py` functions.
