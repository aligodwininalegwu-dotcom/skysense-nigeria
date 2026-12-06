"""Cleaning and feature engineering (Section 3.7). Training and prediction share this code."""
import numpy as np
import pandas as pd

import config

BASE = list(config.VARIABLES)
LAGS = (1, 2, 3)
ROLL = 7
FEATURES = (
    BASE
    + [f"{c}_lag{n}" for n in LAGS for c in BASE]
    + ["temp_mean_avg7", "humidity_avg7", "pressure_avg7", "rainfall_sum7",
       "season_sin", "season_cos", "latitude", "longitude", "elevation"]
)

LIMITS = {
    "temp_max": (-10, 55), "temp_min": (-10, 55), "temp_mean": (-10, 55),
    "rainfall": (0, 1000), "humidity": (0, 100), "pressure": (750, 1100),
    "wind_speed": (0, 250), "cloud_cover": (0, 100),
}


def clean(frame):
    """Remove duplicates and impossible values; keep one row for every calendar day."""
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    if frame.empty:
        return frame
    frame = frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), freq="D"))
    frame.index.name = "date"
    for column, (low, high) in LIMITS.items():
        frame.loc[(frame[column] < low) | (frame[column] > high), column] = np.nan
    reversed_range = frame["temp_min"] > frame["temp_max"]
    frame.loc[reversed_range, ["temp_min", "temp_max"]] = np.nan
    return frame


def _fill_short_gaps(series):
    missing = series.isna()
    run = missing.ne(missing.shift()).cumsum()
    short = missing & (missing.groupby(run).transform("sum") <= config.MAX_GAP_DAYS)
    filled = series.interpolate(limit_area="inside")
    return series.where(~short, filled)


def partition_of(dates):
    """Name the data partition of each date."""
    labels = np.select(
        [dates <= pd.Timestamp(config.TRAIN_END),
         dates <= pd.Timestamp(config.VALID_END),
         dates <= pd.Timestamp(config.TEST_END)],
        ["train", "valid", "test"], default="later")
    return pd.Series(labels, index=dates)


def fill_gaps(frame):
    """Interpolate short gaps without borrowing values across partitions."""
    if frame.empty:
        return frame
    groups = partition_of(frame.index)
    return pd.concat([part.apply(_fill_short_gaps) for _, part in frame.groupby(groups, sort=False)])


def build_features(frame, place):
    """One row per base day, describing what is known at the end of that day."""
    data = fill_gaps(clean(frame))
    parts = [data[BASE]]
    parts += [data[BASE].shift(n).add_suffix(f"_lag{n}") for n in LAGS]
    out = pd.concat(parts, axis=1)
    for column in ("temp_mean", "humidity", "pressure"):
        out[f"{column}_avg7"] = data[column].rolling(ROLL).mean()
    out["rainfall_sum7"] = data["rainfall"].rolling(ROLL).sum()
    angle = 2 * np.pi * (out.index + pd.Timedelta(days=1)).day_of_year / 365.25
    out["season_sin"] = np.sin(angle)
    out["season_cos"] = np.cos(angle)
    for key in ("latitude", "longitude", "elevation"):
        out[key] = float(place[key] or 0)
    return out[FEATURES]


def build_dataset(frame, place):
    """Features plus next-day targets. Targets are never interpolated."""
    observed = clean(frame)
    table = build_features(frame, place)
    table["target_date"] = table.index + pd.Timedelta(days=1)
    table["target_temp"] = observed["temp_mean"].shift(-1)
    next_rain = observed["rainfall"].shift(-1)
    table["target_rain"] = (next_rain >= config.RAIN_THRESHOLD_MM).astype(float).where(next_rain.notna())
    table["target_max"] = observed["temp_max"].shift(-1)
    table["target_min"] = observed["temp_min"].shift(-1)
    table["persist_temp"] = observed["temp_mean"]
    table["persist_max"] = observed["temp_max"]
    table["persist_min"] = observed["temp_min"]
    table["persist_rain"] = (observed["rainfall"] >= config.RAIN_THRESHOLD_MM).astype(int)
    table["city"] = place["name"]
    table = table.dropna(subset=FEATURES + ["target_temp", "target_max", "target_min", "target_rain"]).reset_index(drop=True)
    table["partition"] = partition_of(pd.DatetimeIndex(table["target_date"])).to_numpy()
    return table
