"""Command line helper.

    python manage.py setup          download data, train models, create the admin account
    python manage.py data           download new weather data
    python manage.py train          train and evaluate the models
    python manage.py admin          create or reset the administrator password
    python manage.py run            start the website
"""
import secrets
import sys

from werkzeug.security import generate_password_hash

import config
from weatherapp import create_app, db, jobs, train

LOGIN_FILE = config.BASE_DIR / "admin-login.txt"


def make_admin():
    db.init_db()
    password = secrets.token_urlsafe(9)
    db.upsert_admin("admin", generate_password_hash(password))
    LOGIN_FILE.write_text(
        f"Administrator login for the local website\nUsername: admin\nPassword: {password}\n",
        encoding="utf-8")
    print(f"Administrator login saved in {LOGIN_FILE.name}")


def run_training():
    metrics = train.train_all()
    for task in ("temperature", "rain"):
        print(f"\n{task.upper()}  (selected: {metrics[task]['selected']})")
        for name, result in metrics[task]["results"].items():
            for split in ("validation", "test"):
                scores = "  ".join(f"{k}={v:.3f}" for k, v in result[split].items())
                print(f"  {name:20} {split:11} {scores}")


def main(command):
    if command == "data":
        jobs.update_data()
    elif command == "train":
        run_training()
    elif command == "admin":
        make_admin()
    elif command == "setup":
        jobs.update_data()
        run_training()
        if db.get_admin("admin") is None:
            make_admin()
    elif command == "run":
        print("Open http://127.0.0.1:5070 in your browser. Press Ctrl+C to stop.")
        create_app().run(host="127.0.0.1", port=5070, load_dotenv=False)
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
