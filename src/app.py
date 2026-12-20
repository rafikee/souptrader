"""The public dashboard at trade.barada.dev. Flask, server-rendered.

It only reads the database: opened read-only, on each request, never at import.
Pages display what the nightly jobs stored. They do not work out profit.
"""

import os
import sqlite3

from flask import Flask, redirect, render_template, request, url_for

from pages import formats, pnl, screener, swing
from pages.db import connect

app = Flask(__name__)
formats.register(app)

# WSGI entry point. The container runs this under gunicorn (see Dockerfile).
server = app


@app.route("/")
def pnl_page():
    conn = connect()
    try:
        return render_template("pnl.html", active="pnl", **pnl.load(conn, request.args))
    finally:
        conn.close()


@app.route("/screener")
def screener_page():
    conn = connect()
    try:
        return render_template("screener.html", active="screener",
                               **screener.load(conn, request.args))
    finally:
        conn.close()


@app.route("/swing")
def swing_page():
    conn = connect()
    try:
        return render_template("swing.html", active="swing", **swing.load(conn))
    finally:
        conn.close()


@app.route("/screener-performance")
def old_screener_url():
    return redirect(url_for("screener_page"), code=301)


@app.errorhandler(sqlite3.Error)
def database_unavailable(error):
    return render_template("unavailable.html", active=None), 503


if __name__ == "__main__":
    # Local development only. Debug stays off unless asked for: the Werkzeug
    # debugger must never be reachable on the public URL.
    app.run(debug=os.getenv("FLASK_DEBUG") == "1", host="127.0.0.1", port=8050)
