"""Unit, integration and system tests (Section 3.11). Run with:  python -m pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest
from werkzeug.security import generate_password_hash

import config
from weatherapp import create_app, db, openmeteo, predict
from weatherapp.features import FEATURES, build_dataset, build_features, clean, fill_gaps

PLACE = {"name": "Makurdi", "latitude": 7.7, "longitude": 8.5, "elevation": 90}


def sample(days=40, start="2020-01-01"):
    index = pd.date_range(start, periods=days, freq="D")
    values = {"temp_max": 33.0, "temp_min": 23.0, "temp_mean": 28.0, "rainfall": 0.0,
              "humidity": 60.0, "pressure": 1000.0, "wind_speed": 10.0, "cloud_cover": 40.0}
    return pd.DataFrame(values, index=index)


# --- unit tests -----------------------------------------------------------
def test_impossible_values_are_removed():
    frame = sample()
    frame.iloc[3, frame.columns.get_loc("rainfall")] = -4
    frame.iloc[4, frame.columns.get_loc("humidity")] = 140
    result = clean(frame)
    assert np.isnan(result["rainfall"].iloc[3]) and np.isnan(result["humidity"].iloc[4])


def test_only_short_gaps_are_filled():
    frame = sample()
    frame.iloc[5:7, 0] = np.nan      # two days
    frame.iloc[15:25, 0] = np.nan    # ten days
    result = fill_gaps(frame)
    assert result["temp_max"].iloc[5:7].notna().all()
    assert result["temp_max"].iloc[15:25].isna().all()


def test_features_never_look_ahead():
    frame = sample()
    before = build_features(frame, PLACE).loc["2020-01-20"]
    frame.loc["2020-01-21":, ["temp_mean", "rainfall"]] = [5.0, 99.0]
    after = build_features(frame, PLACE).loc["2020-01-20"]
    pd.testing.assert_series_equal(before, after)


def test_targets_are_next_day_values():
    frame = sample()
    frame.loc["2020-01-11", ["temp_mean", "rainfall"]] = [31.0, 1.0]
    table = build_dataset(frame, PLACE)
    row = table[table["target_date"] == "2020-01-11"].iloc[0]
    assert row["target_temp"] == 31.0 and row["target_rain"] == 1
    assert not table[FEATURES].isna().any().any()


def test_partitions_follow_time():
    table = build_dataset(sample(40, "2022-12-15"), PLACE)
    assert set(table.loc[table["target_date"] <= "2022-12-31", "partition"]) == {"train"}
    assert set(table.loc[table["target_date"] >= "2023-01-01", "partition"]) == {"valid"}


# --- integration and system tests ----------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    app = create_app({"TESTING": True})
    db.upsert_admin("tester", generate_password_hash("local-test-only"))
    predict._cache.clear()
    return app.test_client()


def token(client):
    client.get("/admin/login")
    with client.session_transaction() as session:
        return session["csrf"]


@pytest.mark.parametrize("url", ["/", "/performance", "/about", "/admin/login"])
def test_public_pages_load(client, url):
    assert client.get(url).status_code == 200


def test_unknown_location_is_rejected(client):
    assert client.get("/api/forecast?location_id=999").status_code == 400
    assert client.get("/api/forecast?location_id=abc").status_code == 400


def test_lost_connection_gives_a_clear_message(client, monkeypatch):
    def offline(*args, **kwargs):
        raise openmeteo.WeatherServiceError("The weather service could not be reached.")
    monkeypatch.setattr(predict, "load_bundle", lambda: {"metrics": {}})
    monkeypatch.setattr(openmeteo, "fetch_recent", offline)
    response = client.get("/api/forecast?location_id=1")
    assert response.status_code == 502 and "could not be reached" in response.get_json()["error"]


def test_forecast_with_trained_models(client, monkeypatch):
    if not (config.BASE_DIR / "data" / "models" / "bundle.joblib").exists():
        pytest.skip("models not trained")
    monkeypatch.setattr(config, "MODEL_DIR", config.BASE_DIR / "data" / "models")
    today = openmeteo.local_today()
    recent = sample(21, today - pd.Timedelta(days=20))
    monkeypatch.setattr(openmeteo, "fetch_recent", lambda place: recent)
    monkeypatch.setattr(db, "save_prediction", lambda *args: None)
    body = client.get("/api/forecast?location_id=1").get_json()
    assert [d["label"] for d in body["days"]] == ["Tomorrow", "Today"]
    assert all(0 <= d["rain_probability"] <= 100 and 10 < d["temperature"] < 45 for d in body["days"])
    assert all(d["low"] < d["temperature"] < d["high"] for d in body["days"])


def test_service_forecast_is_compared_but_never_fed_to_the_models(client, monkeypatch):
    if not (config.BASE_DIR / "data" / "models" / "bundle.joblib").exists():
        pytest.skip("models not trained")
    monkeypatch.setattr(config, "MODEL_DIR", config.BASE_DIR / "data" / "models")
    today = openmeteo.local_today()
    frame = sample(22, today - pd.Timedelta(days=20))     # ends tomorrow
    monkeypatch.setattr(openmeteo, "fetch_recent", lambda place: frame)
    monkeypatch.setattr(db, "save_prediction", lambda *args: None)
    first = client.get("/api/forecast?location_id=1").get_json()["days"]
    assert first[0]["forecast"]["high"] == 33.0 and first[1]["forecast"]["low"] == 23.0
    frame.iloc[-1] = [45.0, 30.0, 38.0, 80.0, 95.0, 990.0, 40.0, 100.0]
    predict._cache.clear()
    second = client.get("/api/forecast?location_id=1").get_json()["days"]
    keys = ("temperature", "high", "low", "rain_probability")
    assert [[d[k] for k in keys] for d in first] == [[d[k] for k in keys] for d in second]


def test_browser_relayed_weather_is_used_but_not_stored(client, monkeypatch):
    if not (config.BASE_DIR / "data" / "models" / "bundle.joblib").exists():
        pytest.skip("models not trained")
    monkeypatch.setattr(config, "MODEL_DIR", config.BASE_DIR / "data" / "models")

    def busy(*args, **kwargs):
        raise openmeteo.WeatherServiceError("The weather service answered with error 429.")
    monkeypatch.setattr(openmeteo, "fetch_recent", busy)
    refused = client.get("/api/forecast?location_id=1")
    assert refused.status_code == 502 and refused.get_json()["fallback"].startswith(config.FORECAST_URL)

    frame = sample(21, openmeteo.local_today() - pd.Timedelta(days=20))
    daily = {name: frame[column].tolist() for column, name in config.VARIABLES.items()}
    daily["time"] = [str(d.date()) for d in frame.index]
    csrf = token(client)
    send = lambda weather: client.post("/api/forecast",
                                       data={"csrf": csrf, "location_id": 1, "weather": weather})
    good = send(json.dumps({"daily": daily}))
    assert good.status_code == 200 and len(good.get_json()["days"]) == 2
    assert db.record_summary()["predictions"] == 0 and db.record_summary()["total"] == 0
    daily["time"] = ["2001-01-01"] * 21
    assert send(json.dumps({"daily": daily})).status_code == 502
    assert send("not json").status_code == 400
    assert send("[1]").status_code == 502


def test_admin_needs_login(client):
    assert client.get("/admin").status_code == 302
    assert client.get("/admin/status").status_code == 302


def test_login_flow(client):
    csrf = token(client)
    bad = client.post("/admin/login", data={"csrf": csrf, "username": "tester", "password": "nope"})
    assert bad.status_code == 401
    good = client.post("/admin/login", data={"csrf": csrf, "username": "tester", "password": "local-test-only"})
    assert good.status_code == 302
    assert client.get("/admin").status_code == 200


def test_pressing_sign_in_twice_still_lands_on_the_dashboard(client):
    form = {"csrf": token(client), "username": "tester", "password": "local-test-only"}
    client.post("/admin/login", data=form)
    again = client.post("/admin/login", data=form)
    assert again.status_code == 302 and again.headers["Location"].endswith("/admin")


def test_forms_without_token_are_refused(client):
    assert client.post("/admin/task/retrain").status_code == 400


def test_retraining_is_off_when_hosted(client, monkeypatch):
    csrf = token(client)
    client.post("/admin/login", data={"csrf": csrf, "username": "tester", "password": "local-test-only"})
    monkeypatch.setattr(config, "HOSTED", True)
    page = client.get("/admin").get_data(as_text=True)
    assert "Retrain models" not in page and "Update weather data" in page
    with client.session_transaction() as session:
        csrf = session["csrf"]
    assert client.post("/admin/task/retrain", data={"csrf": csrf}).status_code == 404


def test_passwords_are_stored_hashed(client):
    assert "local-test-only" not in db.get_admin("tester")["password_hash"]
