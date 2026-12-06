import json
import secrets
import time
from functools import wraps

from flask import (Blueprint, abort, flash, jsonify, redirect, render_template, request, session,
                   url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import config
from . import db, jobs, openmeteo, predict, train

bp = Blueprint("web", __name__)
_failures = {}
MAX_FAILURES, WINDOW = 5, 300
_DUMMY_HASH = generate_password_hash(secrets.token_hex(8))


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(24)
    return session["csrf"]


@bp.app_context_processor
def inject():
    return {"csrf_token": csrf_token}


@bp.before_app_request
def check_csrf():
    if request.method == "POST":
        sent = request.form.get("csrf", "")
        if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
            # A second press of "Sign in" arrives after the first has already signed in.
            if request.endpoint == "web.login" and session.get("admin"):
                return redirect(url_for("web.admin"))
            abort(400, "The form has expired. Go back, reload the page and try again.")


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not session.get("admin"):
            return redirect(url_for("web.login"))
        return view(*args, **kwargs)
    return wrapper


@bp.get("/")
def home():
    return render_template("index.html", locations=db.locations(), metrics=train.load_metrics())


@bp.route("/api/forecast", methods=["GET", "POST"])
def api_forecast():
    location_id = request.values.get("location_id", type=int)
    if location_id is None or db.location(location_id) is None:
        return jsonify(error="Choose a location from the list."), 400
    supplied = None
    if request.method == "POST":
        try:
            supplied = json.loads(request.form.get("weather", ""))
        except (ValueError, RecursionError):
            return jsonify(error="The weather data could not be read."), 400
    try:
        return jsonify(predict.forecast(location_id, supplied))
    except openmeteo.WeatherServiceError as error:
        return jsonify(error=str(error), fallback=openmeteo.recent_url(db.location(location_id))), 502
    except predict.PredictionError as error:
        return jsonify(error=str(error)), 503


@bp.get("/performance")
def performance():
    return render_template("performance.html", metrics=train.load_metrics())


@bp.get("/about")
def about():
    return render_template("about.html", metrics=train.load_metrics())


@bp.route("/admin/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        client = request.remote_addr or "local"
        recent = [t for t in _failures.get(client, []) if time.monotonic() - t < WINDOW]
        if len(recent) >= MAX_FAILURES:
            flash("Too many failed attempts. Wait five minutes and try again.", "error")
            return render_template("login.html"), 429
        username = request.form.get("username", "").strip()[:64]
        password = request.form.get("password", "")[:128]
        account = db.get_admin(username)
        valid = check_password_hash(account["password_hash"] if account else _DUMMY_HASH, password)
        if account and valid:
            _failures.pop(client, None)
            session.clear()
            session["admin"] = account["username"]
            session.permanent = True
            return redirect(url_for("web.admin"))
        _failures[client] = recent + [time.monotonic()]
        flash("Wrong username or password.", "error")
        return render_template("login.html"), 401
    return render_template("login.html")


@bp.post("/admin/logout")
def logout():
    session.clear()
    return redirect(url_for("web.home"))


@bp.get("/admin")
@login_required
def admin():
    return render_template("admin.html", summary=db.record_summary(), metrics=train.load_metrics(),
                           predictions=db.recent_predictions(), status=jobs.runner.status,
                           hosted=config.HOSTED)


@bp.post("/admin/task/<name>")
@login_required
def start_task(name):
    if name not in jobs.TASKS or (config.HOSTED and name == "retrain"):
        abort(404)
    if not jobs.runner.start(*jobs.TASKS[name]):
        flash("Another task is still running.", "error")
    return redirect(url_for("web.admin"))


@bp.get("/admin/status")
@login_required
def task_status():
    return jsonify(jobs.runner.status)
