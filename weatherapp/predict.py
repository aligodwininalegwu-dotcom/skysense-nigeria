"""The prediction service (the flowchart of Figure 3.4)."""
import threading
import time

import joblib
import pandas as pd

import config
from . import db, openmeteo
from .features import build_features

CACHE_SECONDS = 3600
_cache, _model = {}, {"mtime": None, "bundle": None}
_lock = threading.Lock()


class PredictionError(RuntimeError):
    pass


def load_bundle():
    path = config.MODEL_DIR / "bundle.joblib"
    if not path.exists():
        raise PredictionError("The models have not been trained yet.")
    with _lock:
        mtime = path.stat().st_mtime_ns
        if _model["mtime"] != mtime:
            _model.update(mtime=mtime, bundle=joblib.load(path))
        return _model["bundle"]


def recent_weather(place):
    key = place["location_id"]
    cached = _cache.get(key)
    if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
        return cached[1]
    frame = openmeteo.fetch_recent(place)
    _cache[key] = (time.monotonic(), frame)
    return frame


def supplied_weather(payload):
    """Check weather data relayed by a visitor's browser before it is used."""
    frame = openmeteo.parse_daily(payload).sort_index()
    today = openmeteo.local_today()
    if (not 8 <= len(frame) <= 32 or frame.index.tz is not None or frame.index.has_duplicates
            or frame.index.min() < today - pd.Timedelta(days=31) or frame.index.max() > today + pd.Timedelta(days=1)):
        raise openmeteo.WeatherServiceError("The weather service returned unexpected data.")
    return frame


def predict_day(bundle, features, base_day):
    if base_day not in features.index or features.loc[base_day].isna().any():
        raise PredictionError("Recent weather data for this location is incomplete. Try again later.")
    row = features.loc[[base_day], bundle["features"]]
    temperature, high, low = (float(bundle[k].predict(row)[0]) for k in ("temperature", "high", "low"))
    rain = float(bundle["rain"].predict_proba(row)[0, 1])
    return temperature, high, low, rain


def _number(value):
    return None if pd.isna(value) else round(float(value), 1)


def service_forecast(frame, day):
    """The weather service's own forecast for a day, shown beside the models for comparison."""
    if day not in frame.index or pd.isna(frame.loc[day, "temp_mean"]):
        return None
    row = frame.loc[day]
    return {"temperature": _number(row["temp_mean"]), "high": _number(row["temp_max"]),
            "low": _number(row["temp_min"]), "rainfall": _number(row["rainfall"]),
            "rain_chance": _number(row.get("rain_chance", float("nan")))}


def forecast(location_id, supplied=None):
    """`supplied` is browser-relayed data: used for that visitor only, never stored or cached."""
    place = db.location(location_id)
    if place is None:
        raise PredictionError("Unknown location.")
    bundle = load_bundle()
    metrics = bundle["metrics"]
    recent = recent_weather(place) if supplied is None else supplied_weather(supplied)
    today = openmeteo.local_today()
    # The models never see the forecast rows: only days up to today.
    features = build_features(recent[recent.index <= today], place)

    days = []
    # Tomorrow uses today's values, which are still partly estimated by the weather service.
    # Today uses only completed days.
    for label, base, provisional in (("Tomorrow", today, True),
                                     ("Today", today - pd.Timedelta(days=1), False)):
        temperature, high, low, rain = predict_day(bundle, features, base)
        target = base + pd.Timedelta(days=1)
        days.append({"label": label, "date": str(target.date()), "temperature": round(temperature, 1),
                     "high": round(high, 1), "low": round(low, 1), "forecast": service_forecast(recent, target),
                     "rain_probability": round(rain * 100), "rain_expected": rain >= 0.5,
                     "provisional": provisional})
        if supplied is None:
            db.save_prediction(location_id, metrics["temperature"]["model_id"], metrics["rain"]["model_id"],
                               str(target.date()), temperature, rain, high, low)

    completed = recent[recent.index < today].dropna(how="all")
    if supplied is None:
        db.save_records(location_id, completed, source="recent")
    last = completed.iloc[-1]
    history = completed.tail(14)

    temp, rain = metrics["temperature"], metrics["rain"]
    return {
        "location": {k: place[k] for k in ("location_id", "name", "latitude", "longitude", "elevation")},
        "days": days,
        "observed": {"date": str(completed.index[-1].date()),
                     **{c: _number(last[c]) for c in config.VARIABLES}},
        "history": {"dates": [str(d.date()) for d in history.index],
                    **{c: [_number(v) for v in history[c]]
                       for c in ("temp_max", "temp_mean", "temp_min", "rainfall")}},
        "models": {"temperature": temp["selected"], "rain": rain["selected"],
                   "mae": round(temp["results"][temp["selected"]]["test"]["mae"], 2),
                   "accuracy": round(rain["results"][rain["selected"]]["test"]["accuracy"] * 100, 1)},
    }
