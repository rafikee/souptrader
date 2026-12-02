# SoupTrader

Two things that share one SQLite database:

1. **A dashboard** (Dash) showing my trading performance and how the stock screener's picks
   would have done. It only reads the database.
2. **Two scheduled jobs** that write it:
   - `src/alpaca_update_db.py` + `src/summary_update.py` pull fills, fees and transfers from
     Alpaca every night and rebuild the summary tables.
   - `src/screener/main_v2.py` runs a CANSLIM-style screen every weekday evening. finviz
     supplies the list of stocks that pass the fundamental filters, Alpaca supplies the price
     history used to score them, and the result goes to a Google Sheet.

## How screener performance is measured

The screener runs after the market closes, so its picks cannot be bought at that day's close.
`src/screener/tracker.py` buys each stock at the **next trading day's opening price** after it
first appears on the list and sells it at the next opening price after it drops off. Those
are the prices a market-on-open order would have filled at.

## Running it

Everything runs from one container image, built by GitHub Actions on every push to `main`.
The dashboard is that image's default command. The jobs run the same image with the database
directory and the credentials mounted in; `pi/run-job.sh` is the cron wrapper that does it.

The jobs need a `.env` with `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY`, and the screener
needs a Google service account key at `src/screener/service_account.json`. Neither is in the
repository or the image.

`CLAUDE.md` has the deployment details.

## Database tables

- `trades`, `funds`, `swings_funding`: raw data from Alpaca, plus history loaded by hand
- `monthly_summary`, `quarterly_summary`, `yearly_summary`, `yearly_stock_pnl`: rebuilt nightly
- `screener_tracker`: one row per stock per day it was on the screener's list
- `screener_signals`: one row per hypothetical trade

The v1 screener and the backtesting code were removed on 2026-12-01. They are still in git
under the tag `archive/v1-screener-and-backtesting`.
