"""Checks that the database and Alpaca agree on what is held and on the cash.

This is the safety net under everything else, in two parts.

Positions: a fill the sync missed, a spin-off, a split, a symbol change. Each
one leaves the database holding a different number of shares than Alpaca.

Cash: everything the share counts cannot see. A wrong amount, a missed fee or
dividend, a kind of account activity the sync does not copy. Every Alpaca row
in the database moves cash, so the rows add up to a balance, and that balance
has to be the one Alpaca reports.

Only share counts are compared for positions. Cost is not, because Alpaca reports average
cost and the database matches first-in-first-out, so the two differ on a
partly sold position even when both are right. Options are not compared
either: the database books them as cash and keeps no option positions.
"""

from datetime import date, timedelta

# Alpaca reports fractional shares to 9 places; anything under this is rounding.
TOLERANCE = 1e-4

# Cash may differ by this much either way before it is reported.
CASH_TOLERANCE = 1.00

# Alpaca takes the regulatory fees on a sell out of the cash balance at once
# but lists them as activities a day or more later, so after a sell the
# database is briefly the higher of the two. Those fees have never been more
# than about 0.003% of what the sell brought in. The database may therefore be
# higher by up to this share of the last few days' sells, and by no more than
# CASH_TOLERANCE once those days have passed.
UNPOSTED_FEE_RATE = 0.0001
UNPOSTED_FEE_DAYS = 5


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


def database_cash(conn):
    """The cash balance the Alpaca rows in the database add up to.

    Rows entered by hand for a corporate action (id 'manual-...') are left out,
    because a spin-off or a split moves shares and cost, not cash. One that did
    move cash, a cash merger for example, gets an id starting 'manual-cash-'
    and is counted like any other row.
    """
    transfers = conn.execute("""
        SELECT COALESCE(SUM(CASE type WHEN 'CSD' THEN amount WHEN 'CSW' THEN -amount ELSE 0 END), 0)
        FROM funds WHERE platform = 'alpaca'
    """).fetchone()[0]
    activity = conn.execute("""
        SELECT COALESCE(SUM(CASE
            WHEN asset_class IN ('us_equity', 'us_option') AND side = 'buy' THEN -amount
            WHEN asset_class IN ('us_equity', 'us_option') AND side = 'sell' THEN amount
            WHEN asset_class = 'fee' THEN -amount
            WHEN asset_class IN ('dividend', 'interest') THEN amount
            ELSE 0 END), 0)
        FROM trades
        WHERE platform = 'alpaca' AND (id NOT LIKE 'manual-%' OR id LIKE 'manual-cash-%')
    """).fetchone()[0]
    return transfers + activity


def recent_sell_proceeds(conn, today):
    since = (today - timedelta(days=UNPOSTED_FEE_DAYS)).isoformat()
    return conn.execute("""
        SELECT COALESCE(SUM(amount), 0) FROM trades
        WHERE platform = 'alpaca' AND side = 'sell'
          AND asset_class IN ('us_equity', 'us_option') AND filled_time >= ?
    """, (since,)).fetchone()[0]


def check_cash(conn, alpaca, today=None):
    """A list with one sentence if the cash balances disagree, else empty."""
    ours = database_cash(conn)
    theirs = float(alpaca.account()["cash"])
    allowance = recent_sell_proceeds(conn, today or date.today()) * UNPOSTED_FEE_RATE
    difference = ours - theirs
    if -CASH_TOLERANCE <= difference <= CASH_TOLERANCE + allowance:
        print(f"Cash matches Alpaca: ${theirs:,.2f} (the database adds up to ${ours:,.2f}).")
        return []
    return [f"the database adds up to ${ours:,.2f}, Alpaca has ${theirs:,.2f}, "
            f"a difference of ${difference:+,.2f}"]
