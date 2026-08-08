"""
crop_recommendation.py
-----------------------
Ensemble (stacked) classifier that recommends the most suitable crop
for a given field based on soil nutrients (N, P, K, pH) and climate
conditions (temperature, humidity, rainfall).

Base learners : Random Forest, Extra Trees, XGBoost, LightGBM
Meta learner  : Logistic Regression (on out-of-fold base predictions)
"""

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def build_model(random_state=42):
    base_learners = [
        ("rf", RandomForestClassifier(n_estimators=150, max_depth=12, random_state=random_state, n_jobs=-1)),
        ("et", ExtraTreesClassifier(n_estimators=150, max_depth=12, random_state=random_state, n_jobs=-1)),
        ("xgb", XGBClassifier(
            n_estimators=120, max_depth=5, learning_rate=0.1,
            subsample=0.85, colsample_bytree=0.85, eval_metric="mlogloss",
            random_state=random_state, verbosity=0, n_jobs=-1,
        )),
        ("lgbm", LGBMClassifier(
            n_estimators=120, max_depth=6, learning_rate=0.1,
            subsample=0.85, colsample_bytree=0.85, random_state=random_state, verbose=-1, n_jobs=-1,
        )),
    ]
    model = StackingClassifier(
        estimators=base_learners,
        final_estimator=LogisticRegression(max_iter=2000),
        cv=3,
        n_jobs=None,
        passthrough=False,
    )
    return model


def train_and_evaluate(df, random_state=42):
    X = df[FEATURES].values
    y_raw = df["label"].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=random_state, stratify=y
    )

    model = build_model(random_state)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "cv_f1_macro_mean": cv_scores.mean(),
        "cv_f1_macro_std": cv_scores.std(),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_f1_macro": f1_score(y_test, y_pred, average="macro"),
        "report": classification_report(y_test, y_pred, target_names=le.classes_, digits=3),
    }

    artifacts = {
        "model": model,
        "scaler": scaler,
        "label_encoder": le,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "feature_names": FEATURES,
    }
    return metrics, artifacts
