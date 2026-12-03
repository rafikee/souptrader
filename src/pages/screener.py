"""What the Screener page shows: tonight's list, then how the tracker's
hypothetical positions have done.

The $10,000-per-stock figures (shares, value, profit) are worked out here from
the prices the tracker stored. That is the one place a page computes instead of
displaying, kept from the old page. Moving it into the tracker is noted in
CLAUDE.md as future work.
"""

import sqlite3
from datetime import date, datetime

from screener.screener_list import load_latest

VERSION = "v2"
HYPOTHETICAL_INVESTMENT = 10_000

BUYING = "Buys at next open"
SELLING = "Sells at next open"

SHARIA_LABELS = {
    "COMPLIANT": "Compliant", "QUESTIONABLE": "Questionable", "FAILED": "Failed",
    "UNKNOWN": "Unknown", "NOT CHECKED": "Not checked",
}


def _days(start, end):
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def open_positions(conn, today=None):
    """Everything not yet sold: waiting to buy, held, or waiting to sell."""
    today = (today or date.today()).isoformat()
    try:
        rows = conn.execute("""
            SELECT s.ticker, s.signal_date, s.entry_date, s.entry_price, s.exit_signal_date,
                   t.close_price AS current_price, t.score
            FROM screener_signals s
            LEFT JOIN screener_tracker t
              ON t.ticker = s.ticker AND t.screener_version = s.screener_version
             AND t.date = (SELECT MAX(date) FROM screener_tracker
                           WHERE ticker = s.ticker AND screener_version = s.screener_version)
            WHERE s.screener_version = ? AND s.exit_date IS NULL
            ORDER BY s.signal_date, s.ticker""", (VERSION,)).fetchall()
    except sqlite3.OperationalError:
        return []                        # the tracker tables have not been created
    positions = []
    for row in rows:
        p = dict(row)
        p["status"] = BUYING if p["entry_date"] is None else (
            SELLING if p["exit_signal_date"] else "Open")
        p["days_held"] = _days(p["entry_date"], today) if p["entry_date"] else None
        # Not bought yet means no entry price, so these stay empty for those rows.
        if p["entry_price"] and p["current_price"] is not None:
            p["shares"] = HYPOTHETICAL_INVESTMENT / p["entry_price"]
            p["value"] = p["shares"] * p["current_price"]
            p["pnl"] = p["value"] - HYPOTHETICAL_INVESTMENT
            p["pnl_pct"] = (p["current_price"] - p["entry_price"]) / p["entry_price"] * 100
        else:
            p["shares"] = p["value"] = p["pnl"] = p["pnl_pct"] = None
        positions.append(p)
    return positions


def closed_positions(conn):
    try:
        rows = conn.execute("""
            SELECT ticker, entry_date, exit_date, entry_price, exit_price, return_pct
            FROM screener_signals
            WHERE screener_version = ? AND exit_date IS NOT NULL
            ORDER BY exit_date DESC, ticker""", (VERSION,)).fetchall()
    except sqlite3.OperationalError:
        return []
    closed = []
    for row in rows:
        c = dict(row)
        c["days_held"] = _days(c["entry_date"], c["exit_date"])
        c["pnl"] = HYPOTHETICAL_INVESTMENT / c["entry_price"] * (c["exit_price"] - c["entry_price"])
        closed.append(c)
    return closed


def summary(open_rows, closed_rows):
    # Only positions that have actually been bought count as money deployed.
    held = [p for p in open_rows if p["pnl"] is not None]
    deployed = len(held) * HYPOTHETICAL_INVESTMENT
    unrealized = sum(p["pnl"] for p in held)
    wins = sum(1 for c in closed_rows if c["return_pct"] > 0)
    return {
        "open": len(held),
        "deployed": deployed,
        "value": sum(p["value"] for p in held),
        "unrealized": unrealized,
        "unrealized_pct": unrealized / deployed * 100 if deployed else None,
        "closed": len(closed_rows),
        "win_rate": wins / len(closed_rows) * 100 if closed_rows else None,
        "realized": sum(c["pnl"] for c in closed_rows) if closed_rows else None,
        "avg_return": (sum(c["return_pct"] for c in closed_rows) / len(closed_rows)
                       if closed_rows else None),
    }


def load(conn, args):
    run, rows = load_latest(conn, VERSION)
    show_failed = args.get("failed") == "1"
    failed = sum(1 for row in rows if row["sharia"] == "FAILED")
    for row in rows:
        row["sharia_label"] = SHARIA_LABELS.get(row["sharia"], row["sharia"])
    listed = rows if show_failed else [row for row in rows if row["sharia"] != "FAILED"]

    open_rows = open_positions(conn)
    closed_rows = closed_positions(conn)
    tickers = sorted({c["ticker"] for c in closed_rows})
    ticker = args.get("ticker", "").upper()
    if ticker in tickers:
        closed_rows = [c for c in closed_rows if c["ticker"] == ticker]
    else:
        ticker = ""

    if run:
        day = datetime.strptime(run["run_date"], "%Y-%m-%d")
        run["day"] = day.strftime("%A ") + f"{day.day} " + day.strftime("%B %Y")
    return {
        "run": run, "rows": listed, "failed": failed, "passing": len(rows) - failed,
        "show_failed": show_failed, "open_rows": open_rows, "closed_rows": closed_rows,
        "cards": summary(open_rows, closed_rows), "tickers": tickers, "ticker": ticker,
        "investment": HYPOTHETICAL_INVESTMENT,
    }
