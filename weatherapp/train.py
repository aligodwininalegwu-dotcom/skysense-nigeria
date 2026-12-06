"""Model development and evaluation (Sections 3.8 and 3.9).

Models are fitted on the training years only. Hyperparameters and the winning
algorithm are chosen on the validation year. The test years never influence a choice.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

import config
from . import db
from .features import FEATURES, build_dataset

METRICS_PATH = config.MODEL_DIR / "metrics.json"
BASELINES = ("Persistence", "Climatology")
# task -> (column to predict, the persistence guess for it)
TEMPERATURES = {"temperature": ("target_temp", "persist_temp"), "high": ("target_max", "persist_max"),
                "low": ("target_min", "persist_min")}
LABELS = {"temperature": "average temperature", "high": "day high", "low": "night low", "rain": "rain"}


def candidates():
    seed = config.RANDOM_STATE
    forest = [dict(max_depth=d, min_samples_leaf=leaf) for d in (12, 18) for leaf in (3, 10)]
    boost = [dict(n_estimators=n, max_depth=d) for n in (300, 600) for d in (3, 5)]
    forest_args = dict(n_estimators=200, max_features=0.5, n_jobs=-1, random_state=seed)
    boost_args = dict(learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                      random_state=seed)
    regression = {
        "Linear Regression": [({}, lambda: make_pipeline(StandardScaler(), LinearRegression()))],
        "Random Forest": [(p, lambda p=p: RandomForestRegressor(**forest_args, **p)) for p in forest],
        "XGBoost": [(p, lambda p=p: XGBRegressor(**boost_args, **p)) for p in boost],
    }
    classification = {
        "Logistic Regression": [
            ({"C": c}, lambda c=c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)))
            for c in (0.1, 1.0, 10.0)],
        "Random Forest": [(p, lambda p=p: RandomForestClassifier(**forest_args, **p)) for p in forest],
        "XGBoost": [(p, lambda p=p: XGBClassifier(**boost_args, **p)) for p in boost],
    }
    return regression, classification


def temperature_scores(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def rain_scores(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
    }


def climatology(train, rows, column, window=7):
    """Average of the training years for the same city within +/- `window` days of the date."""
    result = pd.Series(index=rows.index, dtype=float)
    for city, group in rows.groupby("city"):
        history = train[train["city"] == city]
        days = history["target_date"].dt.day_of_year.to_numpy()
        values = history[column].to_numpy(dtype=float)
        table = {}
        for day in range(1, 367):
            distance = np.abs(days - day)
            near = np.minimum(distance, 366 - distance) <= window
            table[day] = values[near].mean() if near.any() else values.mean()
        result.loc[group.index] = group["target_date"].dt.day_of_year.map(table)
    return result.to_numpy()


def load_dataset():
    tables = []
    for place in db.locations():
        records = db.load_records(place["location_id"], source="archive")
        if records.empty:
            raise RuntimeError(f"No historical records for {place['name']}. Download the data first.")
        tables.append(build_dataset(records, place))
    return pd.concat(tables, ignore_index=True)


def fit_task(name, grid, splits, target, score, better, progress):
    """Tune each algorithm on the validation year, then score it on the test years."""
    results, models = {}, {}
    train, valid, test = splits["train"], splits["valid"], splits["test"]
    for algorithm, options in grid.items():
        progress(f"Training {algorithm} for {LABELS[name]}")
        best = None
        for params, make in options:
            model = make().fit(train[FEATURES], train[target].astype(int if name == "rain" else float))
            validation = score(valid[target], model.predict(valid[FEATURES]))
            if best is None or better(validation) > better(best[0]):
                best = (validation, params, model)
        validation, params, model = best
        models[algorithm] = model
        results[algorithm] = {
            "params": params,
            "validation": validation,
            "test": score(test[target], model.predict(test[FEATURES])),
        }
    return results, models


def train_all(progress=print):
    progress("Preparing the dataset")
    data = load_dataset()
    splits = {key: data[data["partition"] == key].reset_index(drop=True)
              for key in ("train", "valid", "test")}
    for key, part in splits.items():
        if part.empty:
            raise RuntimeError(f"The {key} partition has no records.")
    train, valid, test = splits["train"], splits["valid"], splits["test"]

    regression, classification = candidates()
    results, models, best = {}, {}, {}
    for task, (target, _) in TEMPERATURES.items():
        results[task], models[task] = fit_task(
            task, regression, splits, target, temperature_scores, lambda s: -s["rmse"], progress)
    results["rain"], models["rain"] = fit_task(
        "rain", classification, splits, "target_rain", rain_scores, lambda s: s["f1"], progress)

    progress("Scoring the baselines")
    for key, part in (("validation", valid), ("test", test)):
        for task, (target, persist) in TEMPERATURES.items():
            results[task].setdefault("Persistence", {})[key] = temperature_scores(part[target], part[persist])
            results[task].setdefault("Climatology", {})[key] = temperature_scores(
                part[target], climatology(train, part, target))
        results["rain"].setdefault("Persistence", {})[key] = rain_scores(part["target_rain"], part["persist_rain"])
        wet = (climatology(train, part, "target_rain") >= 0.5).astype(int)
        results["rain"].setdefault("Climatology", {})[key] = rain_scores(part["target_rain"], wet)

    for task in TEMPERATURES:
        best[task] = min(models[task], key=lambda a: results[task][a]["validation"]["rmse"])
    best["rain"] = max(models["rain"], key=lambda a: results["rain"][a]["validation"]["f1"])
    best_temp, best_rain = best["temperature"], best["rain"]
    temp_models, rain_models = models["temperature"], models["rain"]

    progress("Analysing results by city and season")
    temp_pred = temp_models[best_temp].predict(test[FEATURES])
    rain_pred = rain_models[best_rain].predict(test[FEATURES])
    rainy = test["target_date"].dt.month.between(4, 10)
    groups = {"by_city": {c: test["city"] == c for c in sorted(test["city"].unique())},
              "by_season": {"April to October": rainy, "November to March": ~rainy}}
    breakdown = {}
    for title, masks in groups.items():
        breakdown[title] = {}
        for label, mask in masks.items():
            mask = mask.to_numpy()
            breakdown[title][label] = {
                "records": int(mask.sum()),
                "rain_days": float(test["target_rain"][mask].mean()),
                "temperature": temperature_scores(test["target_temp"][mask], temp_pred[mask]),
                "rain": rain_scores(test["target_rain"][mask], rain_pred[mask]),
            }

    tn, fp, fn, tp = confusion_matrix(test["target_rain"], rain_pred, labels=[0, 1]).ravel()
    trained_at = db.now()
    entries = [(a, task, r, a == best[task]) for task in results for a, r in results[task].items()]
    ids = db.save_model_info(entries, trained_at)

    metrics = {
        "trained_at": trained_at,
        "records": {key: len(part) for key, part in splits.items()},
        "periods": {key: [str(part["target_date"].min().date()), str(part["target_date"].max().date())]
                    for key, part in splits.items()},
        "features": len(FEATURES),
        **{task: {"selected": best[task], "model_id": ids[task], "results": results[task]} for task in results},
        **breakdown,
    }
    metrics["rain"]["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

    progress("Saving the models")
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {**{task: models[task][best[task]] for task in results},
              "features": FEATURES, "metrics": metrics}
    # Write beside the live file, then swap, so predictions never see half a model.
    draft = config.MODEL_DIR / "bundle.joblib.tmp"
    joblib.dump(bundle, draft, compress=3)
    os.replace(draft, config.MODEL_DIR / "bundle.joblib")
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
