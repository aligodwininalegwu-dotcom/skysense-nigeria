"""Entry point for the online version:  gunicorn wsgi:app"""
import os
import shutil

from werkzeug.security import generate_password_hash

import config
from weatherapp import create_app, db

if not config.DB_PATH.exists() and config.SEED_DB_PATH.exists():
    shutil.copyfile(config.SEED_DB_PATH, config.DB_PATH)

app = create_app()

# The administrator password is typed into the host's settings, never stored in the code.
_password = os.environ.get("ADMIN_PASSWORD", "")
if len(_password) >= 10:
    db.upsert_admin("admin", generate_password_hash(_password))
elif _password:
    app.logger.warning("ADMIN_PASSWORD is shorter than 10 characters; no administrator was set.")
