"""Checks that the database and Alpaca agree on which stocks are held.

This is the safety net under everything else. A fill the sync missed, a
spin-off, a split, a symbol change: each one leaves the database holding a
different number of shares than Alpaca, and nothing else would notice.

Only share counts are compared. Cost is not, because Alpaca reports average
cost and the database matches first-in-first-out, so the two differ on a
partly sold position even when both are right. Options are not compared
either: the database books them as cash and keeps no option positions.
"""

# Alpaca reports fractional shares to 9 places; anything under this is rounding.
TOLERANCE = 1e-4


def database_positions(conn):
    rows = conn.execute("""
        SELECT symbol, SUM(CASE side WHEN 'buy' THEN qty WHEN 'sell' THEN -qty ELSE 0 END)
        FROM trades
        WHERE platform = 'alpaca' AND asset_class = 'us_equity'
        GROUP BY symbol
    """)
    return {symbol: shares for symbol, shares in rows if abs(shares or 0) > TOLERANCE}


def alpaca_positions(alpaca):
    return {p["symbol"]: float(p["qty"]) for p in alpaca.positions()
            if p.get("asset_class") == "us_equity"}


def differences(in_database, at_alpaca):
    """One sentence per stock where the two disagree."""
    found = []
    for symbol in sorted(set(in_database) | set(at_alpaca)):
        ours = in_database.get(symbol, 0.0)
        theirs = at_alpaca.get(symbol, 0.0)
        if abs(ours - theirs) > TOLERANCE:
            found.append(f"{symbol}: database has {ours:g} shares, Alpaca has {theirs:g}")
    return found


def check(conn, alpaca):
    in_database = database_positions(conn)
    found = differences(in_database, alpaca_positions(alpaca))
    if not found:
        print(f"Positions match Alpaca: {len(in_database)} stocks held.")
    return found
