"""
yield_prediction.py
---------------------
Stacked regression ensemble that predicts expected yield (tons/hectare)
from a fusion of satellite (peak-season NDVI), weather (rainfall,
temperature), soil (organic carbon, pH), and farm-management features
(nitrogen applied, irrigation coverage, pest incidence).

Base learners : Random Forest, XGBoost, LightGBM
Meta learner  : Ridge regression on out-of-fold base predictions
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

NUMERIC_FEATURES = [
    "ndvi_peak_season", "seasonal_rainfall_mm", "avg_temperature",
    "soil_organic_carbon", "nitrogen_applied_kg_ha", "irrigation_coverage",
    "pest_incidence_index", "soil_ph",
]
CATEGORICAL_FEATURES = ["crop_type"]


def build_model(random_state=42):
    base_learners = [
        ("rf", RandomForestRegressor(n_estimators=150, max_depth=14, random_state=random_state, n_jobs=-1)),
        ("xgb", XGBRegressor(
            n_estimators=150, max_depth=5, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, random_state=random_state, verbosity=0, n_jobs=-1,
        )),
        ("lgbm", LGBMRegressor(
            n_estimators=150, max_depth=6, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, random_state=random_state, verbose=-1, n_jobs=-1,
        )),
    ]
    model = StackingRegressor(
        estimators=base_learners,
        final_estimator=Ridge(alpha=1.0),
        cv=3,
        n_jobs=None,
        passthrough=True,
    )
    return model


def _prepare_features(df):
    df_enc = pd.get_dummies(df[CATEGORICAL_FEATURES], prefix="crop")
    X = pd.concat([df[NUMERIC_FEATURES].reset_index(drop=True), df_enc.reset_index(drop=True)], axis=1)
    return X


def train_and_evaluate(df, random_state=42):
    X = _prepare_features(df)
    y = df["yield_tons_per_ha"].values
    feature_names = X.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=random_state
    )

    model = build_model(random_state)

    cv = KFold(n_splits=3, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2", n_jobs=1)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    metrics = {
        "cv_r2_mean": cv_scores.mean(),
        "cv_r2_std": cv_scores.std(),
        "test_r2": r2_score(y_test, y_pred),
        "test_mae": mean_absolute_error(y_test, y_pred),
        "test_rmse": rmse,
        "test_mape_pct": float(np.mean(np.abs((y_test - y_pred) / y_test)) * 100),
    }

    artifacts = {
        "model": model,
        "scaler": scaler,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "feature_names": feature_names,
    }
    return metrics, artifacts
