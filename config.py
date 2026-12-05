"""Central settings. The values mirror the design in Chapter Three."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "weather.db"
SEED_DB_PATH = DATA_DIR / "seed.db"    # clean copy used by the online version

# Set on the web host. Retraining needs more memory than a small server has.
HOSTED = os.environ.get("HOSTED") == "1"

TIMEZONE = "Africa/Lagos"          # West Africa Time (UTC+1, no daylight saving)
UTC_OFFSET_HOURS = 1

CITIES = [
    # name, latitude, longitude
    ("Abuja", 9.0765, 7.3986),
    ("Makurdi", 7.7322, 8.5391),
    ("Lagos", 6.5244, 3.3792),
    ("Enugu", 6.4584, 7.5464),
    ("Kano", 12.0022, 8.5920),
    ("Port Harcourt", 4.8156, 7.0498),
]

HISTORY_START = "2015-01-01"
HISTORY_END = "2025-12-31"

# Chronological split (Table 3.4), applied to the date being predicted.
TRAIN_END = "2022-12-31"
VALID_END = "2023-12-31"
TEST_END = "2025-12-31"

RAIN_THRESHOLD_MM = 1.0
MAX_GAP_DAYS = 3                   # longest gap that is filled by interpolation
RANDOM_STATE = 42

# database column -> Open-Meteo daily variable
VARIABLES = {
    "temp_max": "temperature_2m_max",
    "temp_min": "temperature_2m_min",
    "temp_mean": "temperature_2m_mean",
    "rainfall": "precipitation_sum",
    "humidity": "relative_humidity_2m_mean",
    "pressure": "surface_pressure_mean",
    "wind_speed": "wind_speed_10m_max",
    "cloud_cover": "cloud_cover_mean",
}

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
