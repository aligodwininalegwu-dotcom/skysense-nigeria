# SkySense Nigeria

Machine learning-based next-day weather prediction web application (day high, night low and average temperature, and chance of rain, shown beside the Open-Meteo forecast) for Abuja, Enugu, Kano, Lagos, Makurdi and Port Harcourt.

## Start it
Double-click **START APP.bat**, then use http://127.0.0.1:5070 (it opens automatically; refresh if it opens too early). Keep the black window open. An internet connection is needed for predictions and charts.

Administrator login: see `admin-login.txt` (do not share or upload it).

## Setting up on another computer
Install Python 3.12, then in this folder:

    python -m pip install -r requirements.txt
    python manage.py setup      (only needed if the data folder was not copied)
    python manage.py admin      (new administrator password)
    python manage.py run

## Online version
Hosted on Render using `render.yaml`. The server starts from `data/seed.db`, a copy of the database without administrator accounts or saved predictions. Set `ADMIN_PASSWORD` (10 characters or more) in the host's environment settings to enable the `admin` account. Model retraining is switched off online. The free plan sleeps when idle and discards changes made while running.

## Commands
| Command | What it does |
|---|---|
| `python manage.py data` | Download new weather records |
| `python manage.py train` | Train and evaluate all models |
| `python -m pytest -q` | Run the tests |

## Layout
| Path | Contents |
|---|---|
| `config.py` | Cities, dates, thresholds |
| `weatherapp/features.py` | Cleaning and feature engineering |
| `weatherapp/train.py` | Models, baselines, evaluation |
| `weatherapp/predict.py` | Prediction service |
| `weatherapp/routes.py` | Web pages, API and administrator area |
| `wsgi.py` | Entry point for the online version |
| `data/` | SQLite databases, trained models, `metrics.json` |

## Evaluation protocol
Fitted on 2015–2022, tuned and selected on 2023, reported on 2024–2025. Targets are never interpolated. Scores measure agreement with Open-Meteo reanalysis estimates, not rain gauges.

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), free for non-commercial use.
