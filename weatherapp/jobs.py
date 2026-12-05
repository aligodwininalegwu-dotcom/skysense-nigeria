"""Data download and the administrator's background tasks."""
import threading

import pandas as pd

import config
from . import db, openmeteo, train


def update_data(progress=print):
    """Fetch the full history on first run, afterwards only what is new."""
    db.init_db()
    # The reanalysis archive runs a few days behind real time.
    latest = openmeteo.local_today() - pd.Timedelta(days=7)
    total = 0
    for place in db.locations():
        records = db.load_records(place["location_id"], source="archive")
        start = pd.Timestamp(config.HISTORY_START)
        if not records.empty:
            start = records.index.max() + pd.Timedelta(days=1)
        if start > latest:
            continue
        progress(f"Downloading {place['name']} from {start.date()} to {latest.date()}")
        frame, elevation = openmeteo.fetch_history(place, str(start.date()), str(latest.date()))
        frame = frame.dropna(how="all")
        total += db.save_records(place["location_id"], frame)
        if elevation is not None:
            db.set_elevation(place["location_id"], elevation)
    progress(f"Data is up to date ({total} new records)")
    return total


class Runner:
    """Runs one long task at a time and remembers how it went."""

    def __init__(self):
        self._lock = threading.Lock()
        self.status = {"running": False, "task": None, "message": "Idle", "ok": True}

    def start(self, name, work):
        if not self._lock.acquire(blocking=False):
            return False
        self.status = {"running": True, "task": name, "message": "Starting", "ok": True}

        def progress(message):
            self.status = {**self.status, "message": message}

        def run():
            try:
                work(progress)
                self.status = {"running": False, "task": name, "message": f"{name} completed", "ok": True}
            except Exception as error:  # shown to the administrator
                self.status = {"running": False, "task": name,
                               "message": f"{name} failed: {error}", "ok": False}
            finally:
                self._lock.release()

        threading.Thread(target=run, daemon=True).start()
        return True


runner = Runner()
TASKS = {
    "update": ("Data update", update_data),
    "retrain": ("Model training", train.train_all),
}
