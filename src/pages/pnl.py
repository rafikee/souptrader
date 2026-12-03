"""What the P&L page shows. Everything is read from tables the nightly job
wrote (src/pnl/). The only arithmetic here is adding stored figures up: a
running total for the chart, and totals across years or across the trades
listed. Profit itself is never worked out in a page.
"""

import re
import sqlite3
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from .formats import MONTHS

PAGE_SIZE = 50
STALE_AFTER = timedelta(hours=36)     # the job runs every night at 01:00
PACIFIC = ZoneInfo("America/Los_Angeles")

SORTS = {
    "newest": ("Newest first", "closed DESC, id DESC"),
    "gain": ("Biggest gain", "realized_pnl DESC, id DESC"),
    "loss": ("Biggest loss", "realized_pnl ASC, id DESC"),
    "return": ("Best return %", "return_pct DESC, id DESC"),
    "held": ("Longest held", "days_held DESC, id DESC"),
    "size": ("Largest position", "cost DESC, id DESC"),
}


def last_run(conn, now=None):
    """The newest finished run of the nightly job, or None before the first."""
    try:
        row = conn.execute("SELECT * FROM pnl_runs ORDER BY ran_at DESC LIMIT 1").fetchone()
    except sqlite3.OperationalError:
        return None                      # the job has not created the table yet
    if row is None:
        return None
    ran_at = datetime.strptime(row["ran_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    local = ran_at.astimezone(PACIFIC)
    hour = local.strftime("%I:%M %p").lstrip("0")
    failed = [name for name, ok in (("positions", row["positions_ok"]), ("cash", row["cash_ok"]),
                                    ("a sell with no matching shares", row["matched_ok"])) if not ok]
    return {
        "when": f"{local.day} {MONTHS[local.month - 1]} {local.year}, {hour} PT",
        "ok": row["status"] == "ok",
        "failed": failed,
        "stale": (now or datetime.now(timezone.utc)) - ran_at > STALE_AFTER,
    }


def _months_between(first, last):
    year, month = int(first[:4]), int(first[5:7])
    while f"{year}-{month:02d}" <= last:
        yield f"{year}-{month:02d}"
        month += 1
        if month == 13:
            year, month = year + 1, 1


def _running_total(months, monthly, start_label):
    points = [{"label": start_label, "total": 0.0, "change": None}]
    total = 0.0
    for key in months:
        change = monthly.get(key, 0.0)
        total = round(total + change, 2)
        points.append({"label": f"{MONTHS[int(key[5:7]) - 1]} {key[:4]}",
                       "total": total, "change": change})
    return points


def load(conn, args):
    yearly = [dict(row) for row in conn.execute("SELECT * FROM yearly_summary ORDER BY year")]
    monthly = {m: v for m, v in conn.execute("SELECT month, realized_profit FROM monthly_summary")}
    quarterly = {q: v for q, v in conn.execute("SELECT quarter, realized_profit FROM quarterly_summary")}
    context = {"run": last_run(conn), "years": [], "period": None}
    if not yearly or not monthly:
        return context

    years = [row["year"] for row in yearly]
    first_month, last_month = min(monthly), max(monthly)

    wanted = args.get("period", "")
    if wanted == "all":
        period = "all"
    elif wanted.isdigit() and int(wanted) in years:
        period = int(wanted)
    else:
        period = years[-1]

    if period == "all":
        summed = ("realized_profit", "options_profit", "total_fees", "total_dividends",
                  "total_trades_closed")
        stats = {name: round(sum(row[name] or 0 for row in yearly), 2) for name in summed}
        stats["total_trades_closed"] = int(stats["total_trades_closed"])
        title = "All time"
        chart = _running_total(_months_between(first_month, last_month), monthly, "Start")
        quarters = []
    else:
        stats = next(row for row in yearly if row["year"] == period)
        title = str(period)
        shown = [f"{period}-{m:02d}" for m in range(1, 13) if f"{period}-{m:02d}" <= last_month]
        chart = _running_total(shown, monthly, f"Start of {period}")
        quarters = []
        for q in range(4):
            months = []
            for m in range(q * 3 + 1, q * 3 + 4):
                key = f"{period}-{m:02d}"
                # A month after the newest one in the data has not happened yet.
                months.append({"name": MONTHS[m - 1],
                               "value": None if key > last_month else monthly.get(key, 0.0)})
            happened = any(month["value"] is not None for month in months)
            quarters.append({"name": f"Q{q + 1}", "months": months,
                             "value": quarterly.get(f"{period}-Q{q + 1}", 0.0) if happened else None})

    in_period = "" if period == "all" else "AND closed LIKE ?"
    period_args = [] if period == "all" else [f"{period}-%"]

    def closed_trades(order, limit, extra="", extra_args=(), offset=0):
        return [dict(row) for row in conn.execute(
            f"SELECT * FROM round_trips WHERE status = 'closed' {in_period} {extra} "
            f"ORDER BY {order} LIMIT ? OFFSET ?", [*period_args, *extra_args, limit, offset])]

    best = closed_trades("realized_pnl DESC, id", 5, "AND realized_pnl > 0")
    worst = closed_trades("realized_pnl ASC, id", 5, "AND realized_pnl < 0")

    symbol = re.sub(r"[^A-Z0-9.]", "", args.get("symbol", "").upper())[:10]
    sort = args.get("sort") if args.get("sort") in SORTS else "newest"
    extra, extra_args = ("AND symbol = ?", [symbol]) if symbol else ("", [])
    count, net = conn.execute(
        f"SELECT COUNT(*), COALESCE(SUM(realized_pnl), 0) FROM round_trips "
        f"WHERE status = 'closed' {in_period} {extra}", [*period_args, *extra_args]).fetchone()
    pages = max(1, -(-count // PAGE_SIZE))
    page = args.get("page", "1")
    page = min(max(int(page), 1), pages) if page.isdigit() else 1
    trades = closed_trades(SORTS[sort][1], PAGE_SIZE, extra, extra_args, (page - 1) * PAGE_SIZE)

    open_trades = [dict(row) for row in conn.execute(
        "SELECT * FROM round_trips WHERE status = 'open' ORDER BY opened, id")]

    current = {"period": period, "symbol": symbol, "sort": sort, "page": page}

    def link(anchor="", **changes):
        """This page's URL with some of its settings changed."""
        merged = {**current, **changes}
        if "page" not in changes:
            merged["page"] = 1
        defaults = {"period": years[-1], "symbol": "", "sort": "newest", "page": 1}
        query = {k: v for k, v in merged.items() if v != defaults[k]}
        return "/" + ("?" + urlencode(query) if query else "") + anchor

    context.update(
        years=list(reversed(years)), period=period, title=title, stats=stats, chart=chart,
        quarters=quarters, yearly=list(reversed(yearly)), best=best, worst=worst,
        open_trades=open_trades, trades=trades, trade_count=count, trade_net=round(net, 2),
        symbol=symbol, sort=sort, sorts=[(key, label) for key, (label, _) in SORTS.items()],
        page=page, pages=pages, link=link,
    )
    return context
