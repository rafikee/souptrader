# SoupTrader

Two things that share one SQLite database:

1. **A dashboard** (Flask, server-rendered) showing my trading performance and how the stock screener's picks
   would have done. It only reads the database.
2. **Two scheduled jobs** that write it:
   - `src/pnl/` (`python -m src.pnl.nightly`) copies fills, fees, dividends and transfers
     from Alpaca every night, rebuilds the summary tables and the table of trades, and
     checks that the database holds the same positions and the same cash Alpaca does.
   - `src/screener/main_v2.py` runs a CANSLIM-style screen every weekday evening. finviz
     supplies the list of stocks that pass the fundamental filters, Alpaca supplies the price
     history used to score them, and the scored list is stored for the dashboard to show.

## How screener performance is measured

The screener runs after the market closes, so its picks cannot be bought at that day's close.
`src/screener/tracker.py` buys each stock at the **next trading day's opening price** after it
first appears on the list and sells it at the next opening price after it drops off. Those
are the prices a market-on-open order would have filled at.

## How profit is counted

Profit on a stock is booked on the day shares are sold, first-in-first-out, so the monthly
totals move when a sale happens. A trade is a full round trip: it opens when a position goes
from zero shares to some and closes when it is back to zero, however many buys and sells
happen in between. Options are booked as cash in or out on the day of each fill.

## Running it

Everything runs from one container image, built by GitHub Actions on every push to `main`.
The dashboard is that image's default command. The jobs run the same image with the database
directory and the credentials mounted in; `pi/run-job.sh` is the cron wrapper that does it.

The jobs need a `.env` with `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY`. It is not in the
repository or the image.

`CLAUDE.md` has the deployment details.

## Database tables

- `trades`, `funds`, `swings_funding`: raw data from Alpaca and from two Schwab accounts
  (read through SnapTrade), plus history loaded by hand. Rows in `trades` and `funds` have an `owner`, and rows
  marked `long_term` are kept out of every number the website shows
- `monthly_summary`, `quarterly_summary`, `yearly_summary`, `yearly_stock_pnl`: rebuilt nightly
- `round_trips`: one row per trade, from the first buy until the position is back to zero
  shares, including trades that are still open. Rebuilt nightly.
- `screener_tracker`: one row per stock per day it was on the screener's list
- `screener_signals`: one row per hypothetical trade

The v1 screener and the backtesting code were removed on 2026-12-01. They are still in git
under the tag `archive/v1-screener-and-backtesting`.
