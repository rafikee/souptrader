"""Copies new activity from Alpaca into the database.

  orders                 -> trades          (stock and option fills)
  fees                   -> trades          (asset_class 'fee')
  dividends, interest    -> trades          (asset_class 'dividend' / 'interest')
  deposits, withdrawals  -> funds and swings_funding

Every run reads the account's whole history and adds what the database does not
have yet, so a night (or a week) that the job did not run leaves no gap.

Nothing that is already in the database is changed, with one exception: an
order that was only partly filled when it was first seen is updated when more
of it fills.
"""

import re

# OCC option symbol: underlying, expiry (yymmdd), C or P, strike. The underlying
# is all the summaries use, so that is what gets stored, as it always has been.
OPTION_SYMBOL = re.compile(r"^([A-Z]+)\d{6}[CP]\d{8}$")

FEE_TYPES = "FEE"
DIVIDEND_TYPES = "DIV,DIVCGL,DIVCGS,DIVFEE,DIVFT,DIVNRA,DIVROC,DIVTW,DIVTXEX"
INTEREST_TYPES = "INT,INTNRA,INTTW"
TRANSFER_TYPES = "CSD,CSW"

TRADE_COLUMNS = ["id", "side", "filled_time", "amount", "qty", "price", "platform",
                 "status", "category", "symbol", "asset_class", "description", "owner", "strategy"]

# The Alpaca account is Rafik's. Every row says whose it is, because the
# database also holds another person's account (see schwab.py) and shares are
# matched per owner.
OWNER = "Rafik"

# Orders an automated strategy sent carry a client_order_id that starts with the
# strategy's name and a dash. The swing bot (the private rafikee/swing repo,
# 2026-12-20) uses 'swing-'. Its shares are matched apart from Rafik's own
# trades in the same account, so its round trips stay its own.
STRATEGY_PREFIXES = ("swing",)


def strategy_of(order):
    cid = order.get("client_order_id") or ""
    for name in STRATEGY_PREFIXES:
        if cid.startswith(name + "-"):
            return name
    return None


def order_to_row(order):
    """One Alpaca order as a `trades` row, or None if none of it filled.

    Uses the filled quantity, not the ordered one, and takes any order with
    shares filled whatever its final status. An order that fills 154 of 170
    shares and is then cancelled is a real sale of 154 shares; the job used to
    skip those because their status is 'canceled', not 'filled'.
    """
    qty = float(order.get("filled_qty") or 0)
    if qty <= 0:
        return None
    price = float(order["filled_avg_price"])
    asset_class = order["asset_class"]
    symbol = order["symbol"]
    amount = qty * price
    if asset_class == "us_option":
        amount *= 100
        found = OPTION_SYMBOL.match(symbol)
        if found:
            symbol = found.group(1)
    return {
        "id": order["id"],
        "side": order["side"],
        # filled_at is the time of the last execution, and is set for partly
        # filled orders too.
        "filled_time": order.get("filled_at") or order.get("updated_at"),
        "amount": round(amount, 4),
        "qty": qty,
        "price": round(price, 4),
        "platform": "alpaca",
        "status": order["status"],
        "category": "short_term",
        "symbol": symbol,
        "asset_class": asset_class,
        "description": None,
        "owner": OWNER,
        "strategy": strategy_of(order),
    }


def _executed(activities):
    return [a for a in activities if a.get("status") == "executed"]


def fee_to_row(activity):
    return {
        "id": activity["id"],
        "side": None,
        "filled_time": activity["date"],
        "amount": abs(float(activity["net_amount"])),   # stored positive, subtracted later
        "qty": None,
        "price": None,
        "platform": "alpaca",
        "status": None,
        "category": None,
        "symbol": None,
        "asset_class": "fee",
        "description": activity.get("description"),
        "owner": OWNER,
    }


def income_to_row(activity, asset_class):
    """A dividend or interest payment. The amount keeps its sign, so tax withheld
    on a dividend or interest charged on margin counts against the total."""
    return {
        "id": activity["id"],
        "side": None,
        "filled_time": activity["date"],
        "amount": round(float(activity["net_amount"]), 4),
        "qty": None,
        "price": None,
        "platform": "alpaca",
        "status": None,
        "category": "short_term",
        "symbol": activity.get("symbol"),
        "asset_class": asset_class,
        "description": activity.get("description"),
        "owner": OWNER,
    }


def _insert_trades(conn, rows):
    conn.executemany(
        f"INSERT INTO trades ({', '.join(TRADE_COLUMNS)}) "
        f"VALUES ({', '.join('?' * len(TRADE_COLUMNS))})",
        [[row.get(c) for c in TRADE_COLUMNS] for row in rows])


def sync(conn, alpaca):
    """Bring the database up to date with Alpaca. All of it commits, or none."""
    orders = alpaca.orders()
    fees = _executed(alpaca.activities(FEE_TYPES))
    dividends = _executed(alpaca.activities(DIVIDEND_TYPES))
    interest = _executed(alpaca.activities(INTEREST_TYPES))
    transfers = _executed(alpaca.activities(TRANSFER_TYPES))

    stored = {row[0]: row[1] for row in conn.execute(
        "SELECT id, qty FROM trades WHERE platform = 'alpaca'")}
    known_funds = {row[0] for row in conn.execute("SELECT id FROM funds")}
    known_swings = {row[0] for row in conn.execute("SELECT id FROM swings_funding")}

    new_fills, grown = [], []
    for order in orders:
        row = order_to_row(order)
        if row is None:
            continue
        if row["id"] not in stored:
            new_fills.append(row)
            continue
        if abs(float(stored[row["id"]] or 0) - row["qty"]) > 1e-9:
            grown.append(row)

    new_fees = [fee_to_row(a) for a in fees if a["id"] not in stored]
    new_income = (
        [income_to_row(a, "dividend") for a in dividends if a["id"] not in stored]
        + [income_to_row(a, "interest") for a in interest if a["id"] not in stored])

    # Deposits and withdrawals go to both tables, with the same id. `funds`
    # keeps Alpaca's type (CSD in, CSW out), `swings_funding` calls it a flow.
    new_funds, new_swings = [], []
    for a in transfers:
        amount = abs(float(a["net_amount"]))
        if a["id"] not in known_funds:
            new_funds.append((a["id"], a["activity_type"], a["date"], amount, "alpaca", OWNER))
        if a["id"] not in known_swings:
            flow = "in" if a["activity_type"] == "CSD" else "out"
            new_swings.append((a["id"], flow, a["date"], amount, "alpaca"))

    with conn:
        _insert_trades(conn, new_fills + new_fees + new_income)
        conn.executemany(
            "UPDATE trades SET qty = ?, price = ?, amount = ?, status = ?, filled_time = ? "
            "WHERE id = ?",
            [(r["qty"], r["price"], r["amount"], r["status"], r["filled_time"], r["id"])
             for r in grown])
        conn.executemany(
            "INSERT INTO funds (id, type, date, amount, platform, owner) VALUES (?, ?, ?, ?, ?, ?)",
            new_funds)
        conn.executemany(
            "INSERT INTO swings_funding (id, flow, date, amount, platform) VALUES (?, ?, ?, ?, ?)",
            new_swings)

    print(f"Alpaca has {len(orders)} orders. Added {len(new_fills)} fills, {len(new_fees)} fees, "
          f"{len(new_income)} dividend or interest payments, {len(new_funds)} transfers.")
    for row in new_fills:
        print(f"  new fill: {row['filled_time'][:10]} {row['side']} {row['qty']:g} "
              f"{row['symbol']} @ {row['price']} ({row['status']})")
    for row in grown:
        print(f"  filled further: {row['symbol']} order {row['id']} is now {row['qty']:g} shares")
    return {"fills": len(new_fills), "fees": len(new_fees), "income": len(new_income),
            "funds": len(new_funds), "swings": len(new_swings), "updated": len(grown)}
