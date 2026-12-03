"""Tracks how the screener's picks would have done if they were really traded.

The screener runs in the evening, after the market has closed. Nobody can buy a
stock at a closing price they only learned about after the close, so:

  * a stock that appears on the list is bought at the NEXT trading day's open
  * a stock that drops off the list is sold at the NEXT trading day's open

Those are the prices a market-on-open order would have filled at. A signal
therefore spends one day "pending" on each side, until the next run can read
that morning's opening price from Alpaca.

Signal states, by which columns are filled:

  signal_date only                 listed, buys at the next open
  + entry_date/entry_price         open position
  + exit_signal_date               dropped off the list, sells at the next open
  + exit_date/exit_price           closed

`screener_tracker` keeps one row per stock per day it was on the list.
"""

import os
import sqlite3

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(PROJECT_ROOT, 'data', 'souptrader.db')


def _get_conn(db_path=None):
    return sqlite3.connect(db_path or DB_PATH)


def init_tracker_tables(conn):
    conn.execute('''
    CREATE TABLE IF NOT EXISTS screener_tracker (
        ticker TEXT NOT NULL,
        date TEXT NOT NULL,
        close_price REAL,
        score REAL,
        screener_version TEXT NOT NULL,
        PRIMARY KEY (ticker, date, screener_version)
    )
    ''')
    conn.execute('''
    CREATE TABLE IF NOT EXISTS screener_signals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT NOT NULL,
        screener_version TEXT NOT NULL,
        signal_date TEXT NOT NULL,
        entry_date TEXT,
        entry_price REAL,
        exit_signal_date TEXT,
        exit_date TEXT,
        exit_price REAL,
        return_pct REAL
    )
    ''')
    conn.commit()


def alpaca_opens(client):
    """Build the price lookup the tracker uses, on top of an Alpaca data client.

    The returned function takes (tickers, start_date) and gives back
    {ticker: [(date, open), ...]} in date order.

    Prices are adjusted for splits, spin-offs and dividends, so the return on a
    position is what a holder would really have made. Without the spin-off
    adjustment a position held through one shows a loss that never happened:
    the parent's price falls by the value of the shares handed out (MOD's
    earlier prices are 8.6% lower once its 2026-10-02 spin-off of THRM is
    counted). Dividends come along with it, since Alpaca offers spin-offs only
    as part of "all"; that makes the returns total returns.
    """
    from datetime import datetime
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    def fetch(tickers, start_date):
        start = datetime.strptime(start_date, '%Y-%m-%d')
        opens = {}
        for i in range(0, len(tickers), 50):
            chunk = tickers[i:i + 50]
            # SIP is the consolidated tape, so the open is the real opening
            # price and not one exchange's first trade.
            bars = client.get_stock_bars(StockBarsRequest(
                symbol_or_symbols=chunk,
                timeframe=TimeFrame.Day,
                start=start,
                adjustment=Adjustment.ALL,
                feed=DataFeed.SIP,
            ))
            for ticker, items in bars.data.items():
                opens[ticker] = sorted(
                    (bar.timestamp.strftime('%Y-%m-%d'), bar.open) for bar in items
                )
        return opens

    return fetch


# A stock that is waiting to be bought or sold and has had no price for this
# many days has stopped trading under that symbol: it was acquired, delisted or
# renamed, and the fill it is waiting for will never come. The tracker then
# closes it itself. Calendar days, so a long weekend is not enough.
STALE_AFTER_DAYS = 7


def _days_between(earlier, later):
    from datetime import date
    return (date.fromisoformat(later) - date.fromisoformat(earlier)).days


def _first_open_after(bars, date):
    for bar_date, bar_open in bars:
        if bar_date > date:
            return bar_date, bar_open
    return None


def fill_pending(conn, screener_version, fetch_opens):
    """Give pending buys and sells their fill price: the next trading day's open.

    A signal whose stock has stopped trading (see STALE_AFTER_DAYS) is closed
    here too: a pending buy is dropped, and a pending sell is filled at the last
    price the stock had. Returns one sentence for each of those.
    """
    signals = conn.execute('''
    SELECT id, ticker, signal_date, entry_date, entry_price, exit_signal_date
    FROM screener_signals
    WHERE screener_version = ? AND exit_date IS NULL
    ''', (screener_version,)).fetchall()
    if not signals:
        return []

    tickers = sorted({s[1] for s in signals})
    opens = fetch_opens(tickers, min(s[2] for s in signals))
    # The last day the market was open, as far as these prices show.
    market_day = max((bars[-1][0] for bars in opens.values() if bars), default=None)

    # The last evening each stock was on the list, and the price it had then.
    # After a rename Alpaca may return nothing at all for the old symbol, not
    # even its history, and then this is the last price there is.
    last_listed = {ticker: (day, price) for ticker, day, price in conn.execute('''
        SELECT ticker, MAX(date), close_price FROM screener_tracker
        WHERE screener_version = ? GROUP BY ticker''', (screener_version,))}

    bought = sold = waiting = 0
    closed = []
    for signal_id, ticker, signal_date, entry_date, entry_price, exit_signal_date in signals:
        bars = opens.get(ticker, [])

        last_seen = max(day for day in (signal_date, entry_date, bars[-1][0] if bars else None,
                                        last_listed.get(ticker, (None,))[0]) if day)
        stale = bool(market_day) and _days_between(last_seen, market_day) > STALE_AFTER_DAYS

        if entry_date is None:
            fill = _first_open_after(bars, signal_date)
            if fill is None and stale:
                conn.execute('DELETE FROM screener_signals WHERE id = ?', (signal_id,))
                closed.append(f"{ticker}: no price since {last_seen}, so it stopped trading before "
                              f"it was bought. Dropped, no trade.")
                continue
            if fill is None:
                waiting += 1
                continue
            entry_date, entry_price = fill
            conn.execute(
                'UPDATE screener_signals SET entry_date = ?, entry_price = ? WHERE id = ?',
                (entry_date, entry_price, signal_id))
            bought += 1
        else:
            # After a split, a spin-off or a dividend the adjusted open on the
            # entry date changes. Keep the stored entry price in the same terms
            # as today's prices.
            adjusted = next((o for d, o in bars if d == entry_date), None)
            if adjusted and entry_price and abs(adjusted - entry_price) / entry_price > 0.001:
                print(f"[Tracker] {ticker}: entry price {entry_price} -> {adjusted} (adjusted for a split, spin-off or dividend)")
                entry_price = adjusted
                conn.execute('UPDATE screener_signals SET entry_price = ? WHERE id = ?',
                             (entry_price, signal_id))

        if exit_signal_date is not None:
            fill = _first_open_after(bars, exit_signal_date)
            if fill is None and stale:
                # Sell at the last price it had: its last open if Alpaca still
                # has its history, else the price on its last evening on the list.
                fill = bars[-1] if bars else last_listed.get(ticker, (last_seen, entry_price))
                fill = (max(fill[0], entry_date), fill[1] or entry_price)
                closed.append(f"{ticker}: no price since {last_seen}, so it has stopped trading "
                              f"under that symbol. Sold at its last price, {fill[1]} on {fill[0]}.")
            elif fill is None:
                waiting += 1
                continue
            exit_date, exit_price = fill
            return_pct = round((exit_price - entry_price) / entry_price * 100, 2)
            conn.execute(
                'UPDATE screener_signals SET exit_date = ?, exit_price = ?, return_pct = ? WHERE id = ?',
                (exit_date, exit_price, return_pct, signal_id))
            sold += 1

    conn.commit()
    print(f"[Tracker] {screener_version} | Fills: bought {bought}, sold {sold}, still waiting {waiting}")
    for line in closed:
        print(f"[Tracker] {line}")
    return closed


def record_list(conn, tickers_data, screener_version, run_date):
    """Store today's list and work out which stocks joined it or left it.

    `tickers_data` may be empty: if the screener ran and found nothing, every
    open position gets sold. Do not call this when the screener failed.
    """
    today = {item['ticker'] for item in tickers_data}

    for item in tickers_data:
        conn.execute('''
        INSERT OR REPLACE INTO screener_tracker
            (ticker, date, close_price, score, screener_version)
        VALUES (?, ?, ?, ?, ?)
        ''', (item['ticker'], run_date, item['price'], item.get('score'), screener_version))

    # A second run for the same day can find a stock the first one missed. Take
    # back the sell signal the first run gave it.
    if today:
        conn.execute(f'''
        UPDATE screener_signals SET exit_signal_date = NULL
        WHERE screener_version = ? AND exit_signal_date = ? AND exit_date IS NULL
          AND ticker IN ({",".join("?" * len(today))})
        ''', (screener_version, run_date, *sorted(today)))

    active = conn.execute('''
    SELECT id, ticker, entry_date FROM screener_signals
    WHERE screener_version = ? AND exit_signal_date IS NULL
    ''', (screener_version,)).fetchall()
    active_tickers = {ticker for _, ticker, _ in active}

    dropped = cancelled = 0
    for signal_id, ticker, entry_date in active:
        if ticker in today:
            continue
        if entry_date is None:
            # It left the list before it was ever bought, so there is no trade.
            conn.execute('DELETE FROM screener_signals WHERE id = ?', (signal_id,))
            cancelled += 1
        else:
            conn.execute('UPDATE screener_signals SET exit_signal_date = ? WHERE id = ?',
                         (run_date, signal_id))
            dropped += 1

    new = sorted(today - active_tickers)
    for ticker in new:
        conn.execute('''
        INSERT INTO screener_signals (ticker, screener_version, signal_date)
        VALUES (?, ?, ?)
        ''', (ticker, screener_version, run_date))

    conn.commit()
    print(f"[Tracker] {screener_version} | Date: {run_date} | On list: {len(today)} "
          f"| New: {len(new)} | Continuing: {len(today & active_tickers)} "
          f"| Dropped: {dropped} | Cancelled before buying: {cancelled}")


def update_tracker(tickers_data, screener_version, run_date, fetch_opens, db_path=None):
    """One evening's tracker update.

    run_date is the trading day the list is for (YYYY-MM-DD), not the clock date:
    on a market holiday it is still the last day the market was open.

    Fills come first, so yesterday's buys and sells get this morning's open
    before today's list is compared against them.
    """
    conn = _get_conn(db_path)
    try:
        init_tracker_tables(conn)
        fill_error = None
        try:
            fill_pending(conn, screener_version, fetch_opens)
        except Exception as e:
            # Still record today's list. Pending fills are retried on the next run.
            conn.rollback()
            fill_error = e
            print(f"[Tracker] Could not fetch opening prices: {e}")

        record_list(conn, tickers_data, screener_version, run_date)

        if fill_error is not None:
            raise fill_error
    finally:
        conn.close()
