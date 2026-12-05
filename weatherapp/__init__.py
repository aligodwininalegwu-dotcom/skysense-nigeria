"""Application factory."""
import os
import secrets

from flask import Flask
from werkzeug.middleware.proxy_fix import ProxyFix

import config
from . import db


def _secret_key():
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = config.DATA_DIR / "secret_key"
    if not path.exists():
        path.write_text(secrets.token_hex(32), encoding="ascii")
    return path.read_text(encoding="ascii")


def create_app(test_config=None):
    db.init_db()
    app = Flask(__name__, template_folder="../templates", static_folder="../static")
    app.config.update(SECRET_KEY=_secret_key(), SESSION_COOKIE_HTTPONLY=True,
                      SESSION_COOKIE_SAMESITE="Lax", PERMANENT_SESSION_LIFETIME=3600,
                      MAX_CONTENT_LENGTH=64 * 1024)
    if config.HOSTED:
        # The host terminates HTTPS and forwards the visitor's address.
        app.config["SESSION_COOKIE_SECURE"] = True
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)
    app.config.update(test_config or {})

    from .routes import bp
    app.register_blueprint(bp)

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    return app
