"""How numbers and dates are written on the pages."""

from datetime import date, datetime

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def money(value, places=2, signed=True):
    """+$1,234.56 / -$1,234.56. Without `signed`, a positive has no plus."""
    if value is None:
        return "—"
    sign = "-" if value < 0 else ("+" if signed and value > 0 else "")
    return f"{sign}${abs(value):,.{places}f}"


def whole(value):
    """Signed whole dollars with no dollar sign, for the small tiles: +1,820."""
    if value is None:
        return ""
    if round(value, 2) == 0:
        return "0"
    rounded = round(value)
    if rounded == 0:                 # under a dollar: show the cents, not a coloured 0
        return f"{'+' if value > 0 else '-'}{abs(value):.2f}"
    return f"{'+' if rounded > 0 else '-'}{abs(rounded):,}"


def pct(value, places=2, signed=True):
    if value is None:
        return "—"
    sign = "-" if value < 0 else ("+" if signed and value > 0 else "")
    return f"{sign}{abs(value):.{places}f}%"


def number(value, places=0):
    if value is None:
        return "—"
    return f"{value:,.{places}f}"


def shares(value):
    if value is None:
        return "—"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def tone(value):
    """The CSS class that colours a profit or a loss."""
    if value is None or round(value, 2) == 0:
        return "flat"
    return "gain" if value > 0 else "loss"


def day(value):
    """'2026-06-30' -> '30 Jun 2026'."""
    if not value:
        return "—"
    if not isinstance(value, (date, datetime)):
        value = date.fromisoformat(str(value)[:10])
    return f"{value.day} {MONTHS[value.month - 1]} {value.year}"


def register(app):
    for function in (money, whole, pct, number, shares, tone, day):
        app.jinja_env.filters[function.__name__] = function
