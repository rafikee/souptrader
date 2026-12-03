"""Stores each evening's full screener list, and reads it back for the website.

`screener_list` has one row per stock per run: every stock that passed the
screen, with the numbers it was scored on. That includes the stocks that fail
the sharia check, which the tracker never buys. `screener_runs` has one row per
run, with the market direction and, if something could not be fetched that
evening, a note saying what.

A rerun for the same trading day replaces that day's rows.

Only the standard library is used here, because the dashboard imports this too.
"""

import sqlite3

# Column in the table -> column in the screener's output.
COLUMNS = {
    "ticker": "Ticker", "company": "Company", "sector": "Sector", "industry": "Industry",
    "country": "Country", "market_cap": "Market Cap", "price": "Price", "change": "Change",
    "volume": "Volume", "score": "Score", "rs": "RS", "vol_ratio": "Vol Ratio",
    "base_depth": "Base Depth %", "tightness": "Tightness", "vol_dryup": "Vol Dry-Up",
    "vol_surge": "Vol Surge", "near_pivot": "Near Pivot", "conds_met": "Conds Met",
    "sharia": "Sharia",
}


def init_tables(conn):
    conn.execute('''
    CREATE TABLE IF NOT EXISTS screener_runs (
        run_date TEXT NOT NULL,          -- the trading day the list is for
        screener_version TEXT NOT NULL,
        market_status TEXT,
        note TEXT,                       -- set when the list is incomplete
        PRIMARY KEY (run_date, screener_version)
    )
    ''')
    conn.execute('''
    CREATE TABLE IF NOT EXISTS screener_list (
        run_date TEXT NOT NULL,
        screener_version TEXT NOT NULL,
        ticker TEXT NOT NULL,
        company TEXT,
        sector TEXT,
        industry TEXT,
        country TEXT,
        market_cap REAL,
        price REAL,
        change REAL,                     -- the day's move as a fraction: 0.012 is +1.2%
        volume REAL,
        score REAL,
        rs REAL,
        vol_ratio REAL,
        base_depth REAL,
        tightness REAL,
        vol_dryup INTEGER,
        vol_surge INTEGER,
        near_pivot INTEGER,
        conds_met INTEGER,
        sharia TEXT,
        PRIMARY KEY (ticker, run_date, screener_version)
    )
    ''')


def save_list(conn, rows, screener_version, run_date, market_status, note=None):
    """Replace the stored list for `run_date` with `rows`, all or nothing.

    `rows` are dicts keyed by the screener's own column names (see COLUMNS).
    An empty list is a real result: the screener ran and nothing matched.
    """
    init_tables(conn)
    names = list(COLUMNS)
    with conn:
        conn.execute("DELETE FROM screener_list WHERE run_date = ? AND screener_version = ?",
                     (run_date, screener_version))
        conn.executemany(
            f"INSERT INTO screener_list (run_date, screener_version, {', '.join(names)}) "
            f"VALUES (?, ?, {', '.join('?' * len(names))})",
            [[run_date, screener_version] + [row.get(COLUMNS[name]) for name in names]
             for row in rows])
        conn.execute(
            "INSERT OR REPLACE INTO screener_runs (run_date, screener_version, market_status, note) "
            "VALUES (?, ?, ?, ?)", (run_date, screener_version, market_status, note))


def load_latest(conn, screener_version):
    """The most recent run and its list, or (None, []) if nothing is stored yet.

    Returns (run, rows). `run` has run_date, market_status, note. Each row is a
    dict of the table's columns plus:
      days_on_list  how many runs in a row, ending with this one, it has been on
      is_new        True if it was not on the list of the run before this one.
                    None when there is no earlier run to compare with.
    Rows are ordered best score first.
    """
    try:
        runs = conn.execute(
            "SELECT run_date, market_status, note FROM screener_runs "
            "WHERE screener_version = ? ORDER BY run_date DESC", (screener_version,)).fetchall()
    except sqlite3.OperationalError:
        return None, []          # the tables have not been created yet
    if not runs:
        return None, []
    run_dates = [r[0] for r in runs]
    run = dict(zip(("run_date", "market_status", "note"), runs[0]))

    cursor = conn.execute(
        "SELECT * FROM screener_list WHERE run_date = ? AND screener_version = ? "
        "ORDER BY score DESC, ticker", (run["run_date"], screener_version))
    names = [column[0] for column in cursor.description]
    rows = [dict(zip(names, values)) for values in cursor]

    on_list = {}
    for ticker, run_date in conn.execute(
            "SELECT ticker, run_date FROM screener_list WHERE screener_version = ?",
            (screener_version,)):
        on_list.setdefault(ticker, set()).add(run_date)

    for row in rows:
        dates = on_list[row["ticker"]]
        days = 0
        for run_date in run_dates:
            if run_date not in dates:
                break
            days += 1
        row["days_on_list"] = days
        row["is_new"] = (days == 1) if len(run_dates) > 1 else None
    return run, rows
