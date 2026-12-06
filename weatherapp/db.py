"""SQLite storage (the entities of Figure 3.6 plus the administrator table)."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

import pandas as pd

import config

COLUMNS = list(config.VARIABLES)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS location (
    location_id INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    latitude    REAL NOT NULL,
    longitude   REAL NOT NULL,
    elevation   REAL
);
CREATE TABLE IF NOT EXISTS weather_record (
    record_id   INTEGER PRIMARY KEY,
    location_id INTEGER NOT NULL REFERENCES location(location_id),
    date        TEXT NOT NULL,
    {", ".join(f"{c} REAL" for c in COLUMNS)},
    source      TEXT NOT NULL DEFAULT 'archive',
    UNIQUE (location_id, date)
);
CREATE TABLE IF NOT EXISTS model_info (
    model_id      INTEGER PRIMARY KEY,
    algorithm     TEXT NOT NULL,
    target        TEXT NOT NULL,
    metric_scores TEXT NOT NULL,
    is_selected   INTEGER NOT NULL DEFAULT 0,
    trained_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prediction (
    prediction_id    INTEGER PRIMARY KEY,
    location_id      INTEGER NOT NULL REFERENCES location(location_id),
    model_id         INTEGER REFERENCES model_info(model_id),
    rain_model_id    INTEGER REFERENCES model_info(model_id),
    target_date      TEXT NOT NULL,
    predicted_temp   REAL NOT NULL,
    predicted_high   REAL,
    predicted_low    REAL,
    rain_probability REAL NOT NULL,
    created_at       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS admin (
    admin_id      INTEGER PRIMARY KEY,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    with connect() as c:
        c.executescript(SCHEMA)
        present = {r["name"] for r in c.execute("PRAGMA table_info(prediction)")}
        for column in ("predicted_high", "predicted_low"):     # databases made by earlier versions
            if column not in present:
                c.execute(f"ALTER TABLE prediction ADD COLUMN {column} REAL")
        c.executemany(
            "INSERT OR IGNORE INTO location (name, latitude, longitude) VALUES (?, ?, ?)",
            config.CITIES,
        )


def locations():
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM location ORDER BY name")]


def location(location_id):
    with connect() as c:
        row = c.execute("SELECT * FROM location WHERE location_id = ?", (location_id,)).fetchone()
    return dict(row) if row else None


def set_elevation(location_id, elevation):
    with connect() as c:
        c.execute("UPDATE location SET elevation = ? WHERE location_id = ?", (elevation, location_id))


def save_records(location_id, frame, source="archive"):
    """Insert or refresh daily rows. `frame` is indexed by date."""
    names = ", ".join(COLUMNS)
    marks = ", ".join("?" * (len(COLUMNS) + 3))
    updates = ", ".join(f"{col} = excluded.{col}" for col in COLUMNS + ["source"])
    # Recent forecast-service values never overwrite archive values.
    guard = " WHERE weather_record.source != 'archive'" if source != "archive" else ""
    rows = [
        (location_id, day.strftime("%Y-%m-%d"),
         *(None if pd.isna(v) else float(v) for v in values), source)
        for day, *values in frame[COLUMNS].itertuples()
    ]
    with connect() as c:
        c.executemany(
            f"INSERT INTO weather_record (location_id, date, {names}, source) VALUES ({marks}) "
            f"ON CONFLICT (location_id, date) DO UPDATE SET {updates}{guard}",
            rows,
        )
    return len(rows)


def load_records(location_id, source=None):
    query = f"SELECT date, {', '.join(COLUMNS)} FROM weather_record WHERE location_id = ?"
    args = [location_id]
    if source:
        query += " AND source = ?"
        args.append(source)
    with connect() as c:
        frame = pd.read_sql_query(query + " ORDER BY date", c, params=args, parse_dates=["date"])
    return frame.set_index("date").astype(float)


def record_summary():
    with connect() as c:
        row = c.execute(
            "SELECT COUNT(*) AS total, MIN(date) AS first, MAX(date) AS last FROM weather_record"
        ).fetchone()
        predictions = c.execute("SELECT COUNT(*) FROM prediction").fetchone()[0]
    return {**dict(row), "predictions": predictions}


def save_model_info(entries, trained_at):
    """entries: (algorithm, target, scores, selected). Returns ids of the selected models."""
    selected = {}
    with connect() as c:
        for algorithm, target, scores, is_selected in entries:
            cur = c.execute(
                "INSERT INTO model_info (algorithm, target, metric_scores, is_selected, trained_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (algorithm, target, json.dumps(scores), int(is_selected), trained_at),
            )
            if is_selected:
                selected[target] = cur.lastrowid
    return selected


def save_prediction(location_id, model_id, rain_model_id, target_date, temp, rain_probability,
                    high=None, low=None):
    """One row per location, date and model pair; a repeat request refreshes it."""
    with connect() as c:
        c.execute(
            "DELETE FROM prediction WHERE location_id = ? AND target_date = ? "
            "AND model_id IS ? AND rain_model_id IS ?",
            (location_id, target_date, model_id, rain_model_id),
        )
        c.execute(
            "INSERT INTO prediction (location_id, model_id, rain_model_id, target_date, "
            "predicted_temp, rain_probability, created_at, predicted_high, predicted_low) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (location_id, model_id, rain_model_id, target_date, temp, rain_probability, now(), high, low),
        )


def recent_predictions(limit=15):
    with connect() as c:
        return [dict(r) for r in c.execute(
            "SELECT p.*, l.name FROM prediction p JOIN location l USING (location_id) "
            "ORDER BY p.created_at DESC, p.prediction_id DESC LIMIT ?", (limit,))]


def get_admin(username):
    with connect() as c:
        row = c.execute("SELECT * FROM admin WHERE username = ?", (username,)).fetchone()
    return dict(row) if row else None


def upsert_admin(username, password_hash):
    with connect() as c:
        c.execute(
            "INSERT INTO admin (username, password_hash, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT (username) DO UPDATE SET password_hash = excluded.password_hash",
            (username, password_hash, now()),
        )
