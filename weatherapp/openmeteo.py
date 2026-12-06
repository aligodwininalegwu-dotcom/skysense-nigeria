"""Client for the Open-Meteo weather service (free for non-commercial use, CC BY 4.0)."""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

import config


class WeatherServiceError(RuntimeError):
    """The weather service could not be reached or returned unusable data."""


def local_today():
    zone = timezone(timedelta(hours=config.UTC_OFFSET_HOURS))
    return pd.Timestamp(datetime.now(zone).date())


def _get(url, params, attempts, timeout, wait_if_busy=True):
    full = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(full, headers={"User-Agent": "weather-prediction-app"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == attempts or not wait_if_busy:
                raise WeatherServiceError(f"The weather service answered with error {error.code}.") from error
            time.sleep(65)  # the free service limits requests per minute
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            if attempt == attempts:
                raise WeatherServiceError(
                    "The weather service could not be reached. Check the internet connection."
                ) from error
            time.sleep(2 * attempt)


def parse_daily(payload):
    try:
        daily = payload["daily"]
        frame = pd.DataFrame(
            {column: daily[name] for column, name in config.VARIABLES.items()},
            index=pd.to_datetime(daily["time"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise WeatherServiceError("The weather service returned unexpected data.") from error
    frame.index.name = "date"
    if "precipitation_probability_max" in daily:     # only the forecast service sends this
        try:
            frame["rain_chance"] = daily["precipitation_probability_max"]
        except (TypeError, ValueError) as error:
            raise WeatherServiceError("The weather service returned unexpected data.") from error
    try:
        return frame.astype(float)
    except (TypeError, ValueError) as error:
        raise WeatherServiceError("The weather service returned unexpected data.") from error


def _params(place, **extra):
    return {
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "daily": ",".join(config.VARIABLES.values()),
        "timezone": config.TIMEZONE,
        **extra,
    }


def fetch_history(place, start, end):
    """Daily reanalysis records between two dates. Returns (frame, elevation)."""
    payload = _get(config.ARCHIVE_URL, _params(place, start_date=start, end_date=end),
                   attempts=4, timeout=90)
    return parse_daily(payload), payload.get("elevation")


def _recent_params(place, past_days=20):
    params = _params(place, past_days=past_days, forecast_days=2)     # today and tomorrow
    params["daily"] += ",precipitation_probability_max"
    return params


def recent_url(place):
    """The address a visitor's browser can use when the server is refused as too busy."""
    return f"{config.FORECAST_URL}?{urllib.parse.urlencode(_recent_params(place))}"


def fetch_recent(place, past_days=20):
    """The last few weeks, with the service's own forecast for today and tomorrow."""
    # A visitor is waiting, so a "too many requests" answer is not sat out.
    payload = _get(config.FORECAST_URL, _recent_params(place, past_days),
                   attempts=2, timeout=8, wait_if_busy=False)
    return parse_daily(payload)
