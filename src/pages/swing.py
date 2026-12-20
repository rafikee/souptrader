"""The Swing page: the swing bot's trades and P&L, read from the tables the bot writes itself (swing_*, see the
private rafikee/swing repo). Trades and money only, never the bot's rules. Only the live account's rows are shown;
a dry run writes to a different database file."""

START_VALUE = 20000.0


def _has_tables(conn):
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'swing_%'")}
    return {"swing_trades", "swing_ledger", "swing_meta"} <= names


def load(conn):
    if not _has_tables(conn):
        return {"started": None}
    meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM swing_meta")}
    started = (meta.get("launched") or "").strip('"') or None
    try:
        start = float(meta.get("start_value") or START_VALUE)
    except ValueError:
        start = START_VALUE
    trades = [dict(r) for r in conn.execute("SELECT * FROM swing_trades WHERE mode = 'live' ORDER BY buy_date DESC, id DESC")]
    closed, held = [], []
    for t in trades:
        if t["status"] == "closed":
            t["pnl"] = t["qty"] * (t["sell_px"] - t["buy_px"])
            t["return_pct"] = (t["sell_px"] / t["buy_px"] - 1) * 100
            t["cost"] = t["qty"] * t["buy_px"]
            closed.append(t)
        else:
            t["cost"] = t["qty"] * t["buy_px"]
            held.append(t)
    closed.sort(key=lambda t: (t["sell_date"] or "", t["id"]), reverse=True)
    ledger = [dict(r) for r in conn.execute("SELECT date, value FROM swing_ledger ORDER BY date")]
    realized = sum(t["pnl"] for t in closed)
    wins = sum(1 for t in closed if t["pnl"] > 0)
    last = ledger[-1] if ledger else None
    return {
        "started": started, "start_value": start, "realized": realized, "closed": closed, "held": held,
        "value": last["value"] if last else start, "value_date": last["date"] if last else None,
        "win_rate": wins / len(closed) * 100 if closed else None,
        "chart": [{"label": r["date"], "total": round(r["value"] - start, 2)} for r in ledger],
    }
