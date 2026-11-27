"""Data loading, model training and inference (no Streamlit code here)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"

TASKS = {
    "crop": {
        "csv": "Crop_recommendation.csv",
        "numeric": ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
        "categorical": [],
        "target": "label",
    },
    "fertilizer": {
        "csv": "Fertilizer_Prediction_Expanded.csv",
        "numeric": ["Temparature", "Humidity", "Moisture", "Nitrogen", "Potassium", "Phosphorous"],
        "categorical": ["Soil Type", "Crop Type"],
        "target": "Fertilizer Name",
    },
}


def features(task):
    return TASKS[task]["numeric"] + TASKS[task]["categorical"]


def load_data(task):
    df = pd.read_csv(ROOT / TASKS[task]["csv"])
    df.columns = df.columns.str.strip()
    if task == "fertilizer":
        # A spreadsheet turned the grade "10-26-26" into the date "10/26/2026".
        df["Fertilizer Name"] = df["Fertilizer Name"].replace("10/26/2026", "10-26-26")
    return df


def _candidates():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=100),
        "XGBoost": XGBClassifier(random_state=100, eval_metric="mlogloss", n_jobs=1),
        "SVM": SVC(random_state=100),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Naive Bayes": GaussianNB(),
    }


def _pipeline(task, estimator):
    cfg = TASKS[task]
    prep = ColumnTransformer(
        [("num", StandardScaler(), cfg["numeric"]),
         ("cat", OneHotEncoder(handle_unknown="ignore"), cfg["categorical"])],
        sparse_threshold=0,
    )
    return Pipeline([("prep", prep), ("model", estimator)])


def train(task):
    """Cross-validate every candidate, refit the best on all rows and save it."""
    df = load_data(task)
    X = df[features(task)]
    encoder = LabelEncoder()
    y = encoder.fit_transform(df[TASKS[task]["target"]])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = []
    for name, estimator in _candidates().items():
        cv = cross_validate(_pipeline(task, estimator), X, y, cv=folds,
                            scoring=["accuracy", "f1_macro"])
        scores.append({"Model": name,
                       "Accuracy": float(cv["test_accuracy"].mean()),
                       "Macro F1": float(cv["test_f1_macro"].mean())})
    scores.sort(key=lambda s: s["Accuracy"], reverse=True)

    # SVC has no predict_proba by default, so it is compared but never deployed.
    best = next(s["Model"] for s in scores if s["Model"] != "SVM")
    pipeline = _pipeline(task, _candidates()[best]).fit(X, y)
    importance = permutation_importance(pipeline, X, y, n_repeats=5, random_state=42)
    bundle = {
        "importance": dict(zip(features(task), importance.importances_mean.tolist())),
        "pipeline": pipeline,
        "classes": encoder.classes_.tolist(),
        "best": best,
        "scores": scores,
        "versions": (sklearn.__version__, xgboost.__version__),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_DIR / f"{task}.joblib")
    return bundle


def load_model(task):
    """Load a saved model, training it first if missing or built by other library versions."""
    path = MODEL_DIR / f"{task}.joblib"
    if path.exists():
        bundle = joblib.load(path)
        if bundle["versions"] == (sklearn.__version__, xgboost.__version__):
            return bundle
    return train(task)


def predict_proba(bundle, rows):
    return bundle["pipeline"].predict_proba(rows)


def top_predictions(bundle, row, k=3):
    """Return [(label, probability)] for one input dict, most likely first."""
    probs = predict_proba(bundle, pd.DataFrame([row]))[0]
    order = np.argsort(probs)[::-1][:k]
    return [(bundle["classes"][i], float(probs[i])) for i in order]


def validate_batch(task, df, reference, max_rows=5000):
    """Check an uploaded table; return only the clean feature columns or raise ValueError."""
    df = df.rename(columns=lambda c: str(c).strip())
    cfg = TASKS[task]
    missing = [c for c in features(task) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("The file has no data rows.")
    if len(df) > max_rows:
        raise ValueError(f"Too many rows ({len(df)}); the limit is {max_rows}.")

    out = df[features(task)].copy()
    for col in cfg["numeric"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if not np.isfinite(out[col]).all():
            raise ValueError(f"Column '{col}' has blank or non-numeric values.")
    for col in cfg["categorical"]:
        allowed = {v.lower(): v for v in reference[col].unique()}
        mapped = out[col].astype(str).str.strip().str.lower().map(allowed)
        if mapped.isna().any():
            raise ValueError(f"Column '{col}' must be one of: {', '.join(sorted(allowed.values()))}")
        out[col] = mapped
    return out


def predict_batch(bundle, clean):
    probs = predict_proba(bundle, clean)
    result = clean.copy()
    result["recommendation"] = [bundle["classes"][i] for i in probs.argmax(axis=1)]
    result["confidence"] = probs.max(axis=1).round(3)
    return result


def out_of_range(reference, row, numeric):
    """Inputs outside the training data, where predictions are unreliable."""
    return [(c, float(reference[c].min()), float(reference[c].max()))
            for c in numeric
            if not reference[c].min() <= row[c] <= reference[c].max()]


def dosage(grade, targets, area_ha):
    """Product needed so that no targeted nutrient is over-applied.

    grade and targets are (N, P2O5, K2O): grade in percent, targets in kg/ha.
    Returns (product_kg, supplied_kg, shortfall_kg), or None if the grade
    contains none of the targeted nutrients.
    """
    needed = [t * area_ha for t in targets]
    limits = [n / (pct / 100) for n, pct in zip(needed, grade) if n > 0 and pct > 0]
    if not limits:
        return None
    product = min(limits)
    supplied = [product * pct / 100 for pct in grade]
    shortfall = [max(n - s, 0.0) for n, s in zip(needed, supplied)]
    return product, supplied, shortfall
