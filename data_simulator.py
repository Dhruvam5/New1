"""
data_simulator.py
------------------
Generates realistic, class-conditional synthetic data that stands in for
four real-world data sources used by the platform:

    1. Satellite imagery-derived indices (NDVI, EVI, soil moisture index)
    2. Weather station / reanalysis data (temperature, rainfall, humidity)
    3. Soil lab data (N, P, K, pH, organic carbon, texture)
    4. IoT field sensors (soil moisture probe, leaf wetness, canopy temp)

The generator is deliberately structured so that the target variables
(crop label, health status, yield, risk class) are genuinely predictable
from the features -- with realistic noise and overlap -- so that the
downstream ensemble models have real signal to learn from, and reported
metrics reflect a plausible production system rather than a toy example.
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42


# ----------------------------------------------------------------------
# 1. CROP RECOMMENDATION DATA
# ----------------------------------------------------------------------
CROP_PROFILES = {
    # crop: (N, P, K, temperature, humidity, ph, rainfall)  -- means
    "rice":        (90, 42, 43, 26, 82, 6.4, 220),
    "maize":       (78, 48, 20, 24, 62, 6.2, 95),
    "chickpea":    (40, 68, 80, 19, 17, 7.3, 70),
    "cotton":      (118, 46, 20, 27, 65, 6.9, 85),
    "sugarcane":   (100, 40, 40, 28, 75, 6.7, 180),
    "wheat":       (55, 40, 30, 19, 55, 6.8, 75),
    "groundnut":   (35, 55, 50, 27, 60, 6.3, 90),
    "millet":      (30, 25, 25, 30, 40, 6.5, 55),
    "banana":      (100, 82, 200, 27, 78, 6.0, 150),
    "mango":       (20, 27, 30, 30, 50, 6.1, 100),
}

CROP_STD = np.array([12, 10, 15, 2.5, 8, 0.35, 25])


def generate_crop_recommendation_data(n_per_class=140, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    rows = []
    for crop, means in CROP_PROFILES.items():
        means = np.array(means, dtype=float)
        samples = rng.normal(loc=means, scale=CROP_STD, size=(n_per_class, 7))
        # clip to physically sensible ranges
        samples[:, 0] = np.clip(samples[:, 0], 0, 150)     # N
        samples[:, 1] = np.clip(samples[:, 1], 0, 150)     # P
        samples[:, 2] = np.clip(samples[:, 2], 0, 210)     # K
        samples[:, 3] = np.clip(samples[:, 3], 8, 45)       # temperature
        samples[:, 4] = np.clip(samples[:, 4], 10, 100)     # humidity
        samples[:, 5] = np.clip(samples[:, 5], 3.5, 9.5)    # ph
        samples[:, 6] = np.clip(samples[:, 6], 10, 300)     # rainfall
        df = pd.DataFrame(
            samples,
            columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
        )
        df["label"] = crop
        rows.append(df)
    data = pd.concat(rows, ignore_index=True)
    return data.sample(frac=1, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------
# 2. CROP HEALTH MONITORING DATA (satellite + IoT fusion)
# ----------------------------------------------------------------------
HEALTH_CLASSES = ["Healthy", "Mild Stress", "Moderate Stress", "Severe Stress"]


def generate_health_monitoring_data(n_samples=2200, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed + 1)

    # latent stress level in [0, 1] drives everything else
    stress = rng.beta(1.6, 3.0, size=n_samples)  # skewed toward healthy fields

    ndvi = np.clip(0.86 - 0.55 * stress + rng.normal(0, 0.04, n_samples), 0.05, 0.95)
    evi = np.clip(0.72 - 0.45 * stress + rng.normal(0, 0.035, n_samples), 0.03, 0.85)
    soil_moisture_sat = np.clip(48 - 22 * stress + rng.normal(0, 4, n_samples), 3, 60)  # % (satellite)

    # IoT ground-truth sensors correlate with, but aren't identical to, satellite signal
    iot_soil_moisture = np.clip(soil_moisture_sat + rng.normal(0, 3, n_samples), 2, 65)
    canopy_temp = np.clip(24 + 9 * stress + rng.normal(0, 1.2, n_samples), 18, 42)  # deg C
    leaf_wetness_hours = np.clip(6 - 4.5 * stress + rng.normal(0, 1.0, n_samples), 0, 12)
    chlorophyll_index = np.clip(42 - 24 * stress + rng.normal(0, 3, n_samples), 5, 55)

    ambient_temp = rng.normal(29, 4, n_samples)
    humidity = np.clip(rng.normal(60, 15, n_samples), 15, 100)

    # label from latent stress with soft boundaries (some label noise for realism)
    thresholds = np.array([0.28, 0.52, 0.75])
    base_label_idx = np.digitize(stress, thresholds)
    flip = rng.random(n_samples) < 0.05
    noisy_idx = np.clip(base_label_idx + rng.choice([-1, 1], n_samples) * flip, 0, 3)
    labels = [HEALTH_CLASSES[i] for i in noisy_idx]

    df = pd.DataFrame(
        {
            "ndvi": ndvi,
            "evi": evi,
            "soil_moisture_satellite": soil_moisture_sat,
            "iot_soil_moisture": iot_soil_moisture,
            "canopy_temperature": canopy_temp,
            "leaf_wetness_hours": leaf_wetness_hours,
            "chlorophyll_index": chlorophyll_index,
            "ambient_temperature": ambient_temp,
            "humidity": humidity,
            "health_status": labels,
        }
    )
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------
# 3. YIELD PREDICTION DATA
# ----------------------------------------------------------------------
def generate_yield_prediction_data(n_samples=2200, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed + 2)

    crop_types = rng.choice(
        ["rice", "maize", "wheat", "cotton", "sugarcane"], size=n_samples,
        p=[0.25, 0.25, 0.2, 0.15, 0.15],
    )
    crop_base_yield = {"rice": 4.2, "maize": 5.5, "wheat": 3.4, "cotton": 2.1, "sugarcane": 65}
    crop_ndvi_sensitivity = {"rice": 5.5, "maize": 7.0, "wheat": 4.0, "cotton": 2.6, "sugarcane": 60}

    ndvi_peak = np.clip(rng.normal(0.68, 0.12, n_samples), 0.15, 0.92)
    rainfall_mm = np.clip(rng.normal(850, 250, n_samples), 150, 2000)
    avg_temperature = np.clip(rng.normal(26, 3.5, n_samples), 14, 40)
    soil_organic_carbon = np.clip(rng.normal(0.65, 0.2, n_samples), 0.1, 1.5)
    nitrogen_applied = np.clip(rng.normal(110, 35, n_samples), 20, 250)
    irrigation_coverage = np.clip(rng.beta(2.2, 1.6, n_samples), 0, 1)
    pest_incidence = np.clip(rng.beta(1.5, 5, n_samples), 0, 1)
    soil_ph = np.clip(rng.normal(6.6, 0.6, n_samples), 4.5, 8.5)

    base = np.array([crop_base_yield[c] for c in crop_types])
    ndvi_sens = np.array([crop_ndvi_sensitivity[c] for c in crop_types])

    rainfall_effect = 1 - 0.35 * np.abs((rainfall_mm - 900) / 900)
    temp_effect = 1 - 0.02 * (avg_temperature - 25) ** 2 / 10
    ph_effect = 1 - 0.15 * np.abs(soil_ph - 6.5)
    pest_penalty = 1 - 0.4 * pest_incidence

    yield_value = (
        base
        + ndvi_sens * (ndvi_peak - 0.5)
        + 0.9 * base * (irrigation_coverage - 0.5) * 0.4
        + base * (rainfall_effect - 1) * 0.6
        + base * (temp_effect - 1) * 0.5
        + base * (ph_effect - 1) * 0.3
        + base * (pest_penalty - 1) * 0.5
        + 0.004 * base * (nitrogen_applied - 110)
        + 0.15 * base * (soil_organic_carbon - 0.65)
    )
    yield_value = np.clip(yield_value + rng.normal(0, 0.06 * base, n_samples), 0.1, None)

    df = pd.DataFrame(
        {
            "crop_type": crop_types,
            "ndvi_peak_season": ndvi_peak,
            "seasonal_rainfall_mm": rainfall_mm,
            "avg_temperature": avg_temperature,
            "soil_organic_carbon": soil_organic_carbon,
            "nitrogen_applied_kg_ha": nitrogen_applied,
            "irrigation_coverage": irrigation_coverage,
            "pest_incidence_index": pest_incidence,
            "soil_ph": soil_ph,
            "yield_tons_per_ha": yield_value,
        }
    )
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------
# 4. AGRICULTURAL RISK ASSESSMENT DATA
# ----------------------------------------------------------------------
RISK_CLASSES = ["Low", "Medium", "High", "Critical"]


def generate_risk_assessment_data(n_samples=2000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed + 3)

    # latent "hazard level" in [0,1], roughly uniform so all four risk bands
    # get meaningfully represented (real deployments would see natural
    # class imbalance, but a demo/training set benefits from balance)
    hazard = rng.beta(1.8, 1.8, size=n_samples)

    rainfall_deficit_pct = np.clip(
        -25 + 90 * hazard + rng.normal(0, 12, n_samples), -60, 95
    )
    temperature_anomaly = np.clip(
        -1.5 + 6.5 * hazard + rng.normal(0, 1.1, n_samples), -6, 8
    )
    ndvi_trend_30d = np.clip(
        0.08 - 0.38 * hazard + rng.normal(0, 0.04, n_samples), -0.4, 0.3
    )
    pest_pressure_index = np.clip(0.08 + 0.75 * hazard + rng.normal(0, 0.09, n_samples), 0, 1)
    soil_moisture_deficit = np.clip(-15 + 70 * hazard + rng.normal(0, 9, n_samples), -20, 85)
    historical_yield_volatility = np.clip(0.1 + 0.6 * hazard + rng.normal(0, 0.08, n_samples), 0, 1)
    market_price_volatility = np.clip(0.1 + 0.5 * hazard + rng.normal(0, 0.1, n_samples), 0, 1)
    pesticide_resistance_flag = (rng.random(n_samples) < (0.08 + 0.35 * hazard)).astype(int)

    risk_score = np.clip(hazard + rng.normal(0, 0.04, n_samples), 0, 1)

    thresholds = np.array([0.35, 0.58, 0.80])
    idx = np.digitize(risk_score, thresholds)
    labels = [RISK_CLASSES[i] for i in idx]

    df = pd.DataFrame(
        {
            "rainfall_deficit_pct": rainfall_deficit_pct,
            "temperature_anomaly_c": temperature_anomaly,
            "ndvi_trend_30d": ndvi_trend_30d,
            "pest_pressure_index": pest_pressure_index,
            "soil_moisture_deficit": soil_moisture_deficit,
            "historical_yield_volatility": historical_yield_volatility,
            "market_price_volatility": market_price_volatility,
            "pesticide_resistance_flag": pesticide_resistance_flag,
            "risk_class": labels,
        }
    )
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)
