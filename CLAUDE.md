# souptrader

Two halves that share one repo, one container image and one SQLite database on the baradapi
Pi (`ssh baradapi`):

1. **The dashboard**, a Flask app at **https://trade.barada.dev**. It is public on purpose and
   has no login. It runs in a container on the Pi through Coolify.
2. **Two cron jobs** on the Pi that update the database and run the stock screener. They run
   the same image as the dashboard, in short-lived containers.

Edit code in this checkout on the Mac mini and deploy from here. **There is no checkout on
the Pi any more**, so there is nothing to edit there.

## Dashboard: `git push` to `main` is the deploy

A push that only changes `.md` files does not build or deploy (`paths-ignore` in the
workflow), so `watch-deploy.sh` will find no run for it.

GitHub Actions builds a `linux/arm64` image on a native arm runner, pushes it to
`ghcr.io/rafikee/souptrader:latest`, and calls the Coolify API, which pulls the image and
restarts the container. Moved off Pi-side source builds on 2026-12-01.

```bash
~/.claude/skills/newapp/scripts/watch-deploy.sh souptrader
~/.claude/skills/newapp/scripts/verify-app.sh souptrader zbyslycrbnilyjaybs0pzg65 8050 trade.barada.dev
gh workflow run build-and-deploy -R rafikee/souptrader   # deploy with no code change
```

Run `verify-app.sh` from inside this repo. A 200 from the URL proves nothing on a redeploy,
because the container being replaced answers 200 too. The digest checks are what count.

**Never `docker build` on the Pi.** Source builds peg its load past 20 and drop SSH.

| | |
|---|---|
| Public URL | `https://trade.barada.dev` |
| Image | `ghcr.io/rafikee/souptrader:latest` (public) |
| Coolify app UUID | `zbyslycrbnilyjaybs0pzg65` (project "Soup Trader") |
| Ports | host `8050` → container `8050` |
| Data | bind mount `/home/rafikee/dev/souptrader/data` → `/app/data` |
| Runs as | `app`, uid 10001, under gunicorn |

The deploy call in `.github/workflows/build.yml` is a **POST**. Coolify 4.7 answers a GET on
`/api/v1/deploy` with 405.

### What keeps the public dashboard harmless

The site is open to anyone, so the container is built so that it cannot do damage. Keep all
four of these true:

- **No secrets in the container.** No `.env`, no API keys in
  Coolify env vars. The Alpaca keys are for the live account. The dashboard only reads the
  database and needs none of them.
- **It cannot write the database.** Coolify mounts have no read-only option, so this is done
  with file ownership: the data files on the Pi belong to uid 1000 and the dashboard runs as
  uid 10001, which can read `souptrader.db` (0644) and nothing more. Do not change the
  container user to 1000 and do not loosen permissions on `data/`.
- **gunicorn, never the Flask dev server with `debug=True`.** That exposed the Werkzeug
  debugger on the public URL until 2026-12-01.
- **No page that starts a process or calls a paid API.** The Backtest and Download pages were
  removed for this reason.

The image is public too. `.dockerignore` keeps `.env`, `service_account.json` and the
databases out of it even when someone builds from a checkout that has them.

## Cron jobs: the same image, started by cron

A push to `main` updates the jobs as well as the dashboard. Moved off the Pi-side checkout
and venv on 2026-12-01. The `rafikee` crontab (Pi time is America/Los_Angeles) calls one
wrapper:

| When | Command | What it does |
|---|---|---|
| 01:00 daily | `run-job.sh alpaca-update` | `python -m src.pnl.nightly`: copies new fills, fees, dividends and transfers from Alpaca, then new activity from the two Schwab accounts (through SnapTrade), rebuilds the summary tables and the trade table, then checks the positions and the cash against Alpaca |
| 17:05 Mon–Fri | `run-job.sh screener` | `src/screener/main_v2.py`: CANSLIM screen → the list the website shows + tracker tables |

`/home/rafikee/dev/souptrader/run-job.sh` on the Pi is a hand-installed copy of
[`pi/run-job.sh`](pi/run-job.sh). After changing it: `scp pi/run-job.sh
baradapi:dev/souptrader/run-job.sh`. It pulls `:latest`, then runs the job with
`--user 1000:1000` and these mounted in: `data/`, `logs/` and `.env` (read-only). If
`.env.<job>` exists next to `.env`, that job gets it instead; the log's second line says
which file was used. **The screener runs on paper-account keys** (`.env.screener`, since
2026-12-02): it only reads prices, the account is on Alpaca's free data plan, and free data
is the same for any key. The paper keys get 401 from the live trading API, and a run on them
stored exactly what the run on the live keys had. Only `alpaca-update` gets the live keys.
That is the only moment the secrets are inside a container, and it is never the dashboard's container.

```bash
ssh baradapi '~/dev/souptrader/run-job.sh screener; echo exit $?'   # run one now (safe to repeat)
ssh baradapi 'tail -30 ~/dev/souptrader/logs/screener.log'
ssh baradapi 'tail -30 ~/dev/souptrader/logs/alpaca-update.log'
```

**A failed job sends an ntfy alert** (same topic as the restic jobs; the URL is in
`~/.config/souptrader/ntfy-url` on the Pi) and the wrapper exits with the job's exit code.
Proven end to end on 2026-12-01 with a job that exits 3. For this to keep working, the
Python scripts must exit non-zero when they fail: do not go back to catching an exception
and returning a string. A successful run sends nothing.

The nightly P&L job has one more exit code, **3: it ran and saved everything, but the data
needs a look** (see the next section). That alert goes out at normal priority with the title
"the P&L data needs a look", and repeats every night until the data is fixed.

**Uptime Kuma monitor 22, `souptrader-nightly`, notices a nightly job that never started.**
The wrapper pings it on every run of `alpaca-update`, whatever the exit code, so Kuma covers
"never ran" and ntfy covers "ran and failed" and one problem does not alert twice. The push
URL is in `~/.config/souptrader/kuma-push-url-alpaca-update` on the Pi; the wrapper pings
`kuma-push-url-<job>` for any job that has such a file. The monitor allows 26 hours between
pings. The screener has no such monitor, on purpose: it only runs on weekdays.

On this Mac the repo lives at `~/dev/souq/souptrader` (moved 2026-12-07 with rizq and trade-researcher); every `~/dev/souptrader` path in this file is the **Pi's**, which did not move, because Coolify's bind mount and the Pi crontab point at it.

`~/dev/souptrader` on the Pi is a plain directory, and these exist only there: `data/souptrader.db`,
`.env` (live Alpaca keys and the SnapTrade settings), `.env.screener` (paper keys), `logs/`, and `service_account.json` (the Google key the screener
used until 2026-12-02; nothing mounts it any more). The Pi's nightly
restic backup covers `/home/rafikee/dev`, so they are backed up.

## The P&L job

What Rafik wants from this side: to know what each trade made or lost, and to have an
accurate history of his trading. Accuracy comes before everything else here.

`src/pnl/` is the whole job. `nightly.py` runs four steps:

1. **`sync.py`** reads the account's entire history from Alpaca every night (a handful of
   requests) and adds what the database does not have. It takes every order that has shares
   filled, whatever its final status, and uses the filled quantity. An order that fills 154
   of 170 shares and is then cancelled is a real sale of 154; the old job kept only status
   `filled` and lost exactly that ALAB sale on 2025-08-06. Existing rows are never changed,
   except an order that was partly filled when first seen and has filled further since.
2. **`summary.py`** throws away and rebuilds `monthly_summary`, `quarterly_summary`,
   `yearly_summary`, `yearly_stock_pnl` and `round_trips`, in one transaction.
3. **`reconcile.py`** compares the share count of every stock the database thinks is held at
   Alpaca with Alpaca's own positions.
4. **`reconcile.py`** then adds up the cash every Alpaca row in the database moved
   (transfers, buys, sells, option fills, fees, dividends) and compares it with the cash
   balance Alpaca reports. This catches what share counts cannot: a wrong amount, a missed
   fee, a kind of account activity the sync does not copy. On 2026-12-02 the two agreed to
   the cent once that day's fees were allowed for.

Tests are in `tests/` and run in GitHub Actions before the image is built. They cover the
P&L job, the sharia lookup, the stored screener list, the tracker (`test_tracker.py` steps
it one evening at a time over made-up prices) and the website's pages. Run them here with
`uv run --with pytest --with requests --with Flask --with tzdata python -m pytest`.

### What counts as a trade

**A trade is a full round trip in one stock**: it opens when the position goes from zero
shares to some and closes when it is back to zero. Adding, scaling out and partial fills all
belong to the one trade. `round_trips` has one row per trade, **including trades still
open**, which show the profit realized so far, the shares still held and what those cost.
Win rate and the averages in `yearly_summary` are computed from closed round trips. Before
2026-12-02 every sell order counted as a trade, so those numbers shifted once, for every year.

**Profit is still booked sell by sell.** The monthly, quarterly and yearly totals get the
profit on the shares sold on the day they are sold, so closing half a position shows up that
day. A trade scaled out of across two months is in both months' totals and is one row in
`round_trips`, dated when it closed.

Other rules, all decided on 2026-12-02:

- Shares are matched per owner and per stock (see "The Schwab accounts"), first-in-first-out. Alpaca's app shows average cost, so a partial sell
  can show a different profit there until the position is fully closed.
- Fills are ordered by their real time and dated by the New York day. Rows from older brokers
  only have a date; on those days buys go before sells.
- **Options are cash, not trades.** A fill books cash in or out that day under the
  underlying's ticker. Rafik only sells the occasional covered call and chose to keep it this
  way, so there are no option rows in `round_trips`.
- Rows with category `long_term` or `rsu` are investing and are left out of everything.
- Fees are in the totals and not in the trade rows.
- **`funds` and `swings_funding` are Rafik's, and they are different on purpose** for the
  older brokers: `funds` is all money in and out, `swings_funding` is the money that funded
  trading. Nothing reads them yet but he may use them. The job adds each new Alpaca transfer
  to both. **Do not change their contents or meaning without asking him first.**

### The Schwab accounts, copied through SnapTrade

Added 2026-12-17. `src/pnl/schwab.py` copies Schwab activity into `trades` and `funds`
during step 1 of the nightly job. Schwab is reached through **SnapTrade**
(`src/pnl/snaptrade.py`) with a free Personal key, because Schwab's own developer portal
kept failing. The connections are read-only.

There are two accounts, and **every row in `trades`, `funds` and `round_trips` has an
`owner`**. Everything from before 2026-12-17 is Rafik's.

- **Rafik's Schwab account is all long-term.** Its rows used to be typed in by hand; the
  last hand-entered trade is 2025-05-29 and only later days are copied.
- **The second account belongs to a family member** and holds one long-term fund plus
  short-term trades in stocks. Rafik asked on 2026-12-17 for those trades to count in the
  realized P&L on the website, unlabeled: the site never shows whose a trade is. The owner's
  name is in the database and in the Pi's `.env` only. Keep it out of this repo, which is
  public.

**Long-term rows never show on the website and never may.** He said so on 2026-12-17. It
works because `summary.py` leaves out `long_term` rows and no page reads `funds`.

**Shares are matched per owner** (`matcher.py`), so one person's sell can never close the
other's buy of the same stock. Within one owner the broker still does not matter.

**The swing bot's trades are tagged and matched apart** (added 2026-12-20). The live swing
bot (private repo `rafikee/swing`, run here as `run-job.sh swing`) trades in Rafik's Alpaca
account with `client_order_id`s that start `swing-`. `sync.strategy_of` copies that into
`trades.strategy`, and the matcher keys lots by owner, strategy and stock, so the bot's
round trips (`round_trips.strategy = 'swing'`) never mix with his own. The bot's rules stay
out of this repo; its own tables (`swing_*`) live in the same database and it writes them itself. The **Swing tab** (`/swing`, `src/pages/swing.py`) reads those tables read-only and shows the live bot's trades and P&L only, never its rules; until the bot's first live day it says it has not started.

The settings are in the Pi's `.env`: `SNAPTRADE_CLIENT_ID`, `SNAPTRADE_CONSUMER_KEY`, and
`SNAPTRADE_ACCOUNTS`, which lists the accounts as `owner|account id|long-term symbols|after`
separated by `;`. The symbols are joined with `+`, or `*` for an account that is all
long-term; `after` is the last hand-entered day and is optional. An account that is not
listed is not copied, so connecting another one in SnapTrade does nothing by itself. If the
long-term list of an account ever changes, change it there; rows already written keep their
category. Without the settings the step prints "skipped".

Transfers go to `funds` only, not `swings_funding`. Bank interest is skipped; he chose that.
SnapTrade's history starts 2024-12-31. There is no positions or cash check for Schwab.

A Schwab failure never stops the Alpaca steps. It is printed last and the job exits 3, so
the usual "needs a look" alert carries it. The cases to expect:

- **"SnapTrade's connection to Schwab has stopped working."** Schwab's permission runs out
  every so often. Whoever owns that login signs in again at dashboard.snaptrade.com; nothing
  else to do, the next night catches up.
- **"a '...' was not recorded, because this job does not know that kind."** Something other
  than a buy, sell, dividend, transfer or interest (a split, a fee, an option). Ask Rafik how
  to record it, then teach `schwab.py`. It repeats nightly until then.
- **A sell that could not be matched to shares**, for the second account: shares bought
  before SnapTrade's history starts. The missing buy has to be entered by hand with that
  owner.

### When the nightly job says the data needs a look (exit 3)

The job saved the new data and rebuilt the summaries, and then found one of three things.

**Positions differ from Alpaca's.** The alert names each stock with both share counts.
Almost always this is a corporate action, which arrives without an order: a spin-off, a
split, a merger, a ticker change. These are entered by hand, using the numbers Alpaca booked
(`/v2/positions` for the resulting cost, `/v2/account/activities/SPIN` and friends for the
event). Ids start with `manual-`. The example in the database is MOD spinning off THRM on
2026-10-02, 0.44619 THRM per MOD share, with $2,227.81 of MOD's cost moving to THRM:

```sql
INSERT INTO trades (id, side, filled_time, amount, qty, price, platform, status, category, symbol, asset_class, description) VALUES
 ('manual-20261002-spinoff-THRM', 'buy', '2026-10-02', 2227.81, 49.97328, 44.58, 'alpaca', 'filled', 'short_term', 'THRM', 'us_equity', '...'),
 ('manual-20261002-spinoff-MOD', 'basis_adjustment', '2026-10-02', -2227.81, 0, NULL, 'alpaca', 'filled', 'short_term', 'MOD', 'us_equity', '...');
```

A `buy` row creates the new shares at the cost that moved to them. A `basis_adjustment` row
changes what the shares currently held cost (its amount is signed) without changing how many
there are. Total cost across the two stays what was paid. Alpaca's activity feed for these is
messy (nine rows for this one, including a first attempt it reversed), which is why they are
not generated automatically. Read the positions endpoint, not the feed, for the final numbers.

A row entered by hand is left out of the cash check, because a spin-off or a split moves
shares and cost and no cash. If a corporate action did pay cash (a cash merger, cash in lieu
of a fraction), start that row's id with `manual-cash-` and it is counted.

**The cash differs from Alpaca's.** The alert gives both balances and the difference. The
check allows $1 either way. It also allows the database to be higher by up to 0.01% of the
last 5 days' sells, because Alpaca takes the regulatory fees on a sell out of the balance at
once and lists them as activities a day or more later. Past that, something moved cash that
the database does not have. List the account's activities by type
(`/v2/account/activities`) and look for a type `sync.py` does not copy, or an amount equal
to the difference. If the positions differ too, fix those first: a missing fill throws the
cash off by its whole amount.

**A sell could not be matched to shares.** The database has fewer shares than were sold, so
that sell's profit is not counted. Find the missing buy. With the position check in place
this should always come with a positions alert too.

Take a copy before editing the database by hand: `sqlite3 data/souptrader.db ".backup
~/souptrader-before-<what>-<date>.db"`. Then `run-job.sh alpaca-update` rebuilds everything
and repeats the check.

## The screener and how its picks are tracked

finviz supplies the list of stocks that pass the fundamental filters, Alpaca supplies the
price history used to score them. Alpaca cannot replace finviz: it has no fundamentals.

**finviz is scraped, and it will break again.** `finvizfinance` reads the public screener
page because finviz has no free API. It has broken twice: on 2026-07-14 the page changed and
1.2.0 returned mangled tickers (`AANET` for `ANET`), Alpaca had no data for them, and every
run "succeeded" with an empty list; on 2026-09-30 finviz started answering 1.2.0 with 403.
1.7.1 fixes both. Two things now make the next break loud instead of silent:

- finviz is only reached through `src/screener/finviz_source.py::fetch_universe`, which
  raises on any failure and returns an empty frame only when finviz really matched nothing.
- `main_v2.py` fails the run when fewer than half the finviz tickers have Alpaca data.

**A list with a hole in it is never given to the tracker** (since 2026-12-02). The tracker
sells whatever is missing from tonight's list, so a stock whose Alpaca price fetch failed, or
whose sharia lookup could not reach aatinaa, must not read as a stock that dropped off. When
either happens the run still stores the list for the website (with `NOT CHECKED` as the
sharia status where the lookup failed, and a note the page shows above the table), leaves the
tracker untouched, and exits non-zero, so the alert names the tickers. Run `run-job.sh screener` again once the outage is over; a rerun for the
same trading day is safe, and until then pending buys and sells just wait. These stay
separate from a real skip: Alpaca not knowing a symbol, a stock with under 50 days of
history, and a stock aatinaa does not cover (`UNKNOWN`) are answers, not failures.

When it breaks: check for a newer `finvizfinance` first. The paid fallback is Finviz Elite's
CSV export, which would be a change inside `fetch_universe` only. Decided on 2026-12-01 not
to pay for it yet.

**The tracker prices trades at the next trading day's open**
(`src/screener/tracker.py`). The screener runs after the close, so a stock is bought at the
next open after it first appears on the list and sold at the next open after it drops off.
A signal is therefore pending for one day on each side, until the next evening's run reads
that morning's open from Alpaca (SIP feed, adjusted for splits, spin-offs and dividends
since 2026-12-02, so returns are total returns and an open position's entry price moves down
slightly when its stock pays a dividend; closed trades are never repriced). The run date is the date of the
last SPY bar, not the clock, so holiday runs and reruns are harmless.

**A tracked stock that stops trading** (acquired, delisted, or renamed so its old symbol has
no prices) can never get the fill it is waiting for, so the tracker closes it itself. Once a
stock waiting to be sold has had no price for more than 7 days, it is sold at the last price
it had: its last open if Alpaca still returns its history, else the price on its last evening
on the list. One waiting to be bought is dropped with no trade. The run prints a `[Tracker]`
line for each and does not alert; Rafik chose this on 2026-12-02 over closing them by hand.
A renamed stock that is back on the list under its new symbol shows up as two trades with a
day or two between them. A stock still on the list is never closed this way, whatever
Alpaca returns for it on one night.

Tracking restarted from empty on 2026-12-01 and only covers v2. The old tracker booked every
exit at the last close where the stock was still on the list, which is the price before the
drop that took it off. Repriced at next-open, v2's 366 closed signals went from +6.56%
average and a 52.5% win rate to +2.23% and 33.3%, and v1's from +5.40% to +0.79%. That is why
the old rows were dropped rather than migrated.

Things about the screener that are known and were left alone:

- **v2 uses the same finviz filters v1 did.** The stricter "expanded CANSLIM" set that
  `main_v2.py` used to try first never matched 3 stocks in any of 125 runs, so the fallback
  was always what ran. It was removed on 2026-12-01: the day it did match, the list would
  have shrunk from about 80 names to a handful and the tracker would have sold the rest.
  What makes v2 "CANSLIM" is the scoring, not the universe.
- **Sharia status decides what is tracked.** Stocks marked `FAILED` by the aatinaa API are
  left out. `UNKNOWN` means aatinaa does not cover the stock, and it is tracked.

**The website replaced the Google Sheet on 2026-12-02.** The screener no longer writes the
"Stock Screener" spreadsheet; Rafik keeps the spreadsheet itself as an archive, so do not
delete it. `src/screener/screener_list.py` stores every evening's full list in
`screener_list`, including the stocks that fail the sharia check and every column the sheet
had, and one row per run in `screener_runs` with the market direction. The Screener page
shows the latest list above the tracker's results. Stocks that fail the sharia check are
hidden until the button above the table is pressed, and are then greyed out with the ticker
struck through. "New" and "Days on list" are worked out from the stored lists, which start
on 2026-12-02. Every night is kept, so a date picker for past lists can be added later; he
asked for that to wait.

## Where things stand (2026-12-02)

Done on 2026-12-02, P&L side: the nightly job was rebuilt as `src/pnl/` (see "The P&L job").
It counts partial fills, pulls dividends, tracks trades as round trips and checks the
positions against Alpaca every night. The MOD/THRM spin-off rows were entered by hand that
day, and the first run of the new job brought in the missing ALAB sale and two dividends and
found the positions matching Alpaca. Kuma monitor 22 watches for a job that never starts.
The new job changed five months and nothing else: 2023-07 +0.07 (fractional ADI shares
no longer truncated), 2025-08 +187.88 (ALAB), 2025-09 +2.81 and 2026-06 +1.88 (dividends),
and 2026-12 (new trades).

Rafik's order of work, set that day: P&L accuracy first, the screener second because he is
still iterating on the ideas there, and **the dashboard UI last**. An independent audit the
same evening led to the cash check, the incomplete-list rule, paper keys for the screener,
`schema.sql`, the tracker's tests and the website replacing the Google Sheet. The data side
is settled enough for the UI work to start. The website moved from Dash to Flask the same
night and the P&L page was redone; see "The website".

**`schema.sql` is the live database's schema**, dumped from the Pi on 2026-12-02 and updated on 2026-12-17 when `trades`, `funds` and `round_trips` got their `owner` column. The tests
build their databases from it, and `tests/test_schema.py` fails if a `CREATE TABLE IF NOT
EXISTS` in the code stops matching it (editing one of those does not change the live table).
After changing the live schema, dump it again; the command is at the top of the file.
`sqlite3 new.db < schema.sql` gives an empty database of the right shape, but the data only
comes back from restic. It replaced `src/setup_db.py`, which created a schema years out of
date.

Removed on 2026-12-02 as dead: `src/archive/`, `data/db.py`, `data/upload_csv.py`, and the
`sqlite-web`, `peewee` and `exchange_calendars` packages. Checked the same day: no stock was
ever held at two brokers at once, so matching lots by symbol across brokers has not merged
any trades.

### From 2026-12-01

Done that day: the dashboard is on the GHCR pipeline and hardened; the jobs run from the image;
the screener works again; the tracker was rebuilt and restarted; failures alert; the v1
screener, `src/backtesting/` and the old wrapper scripts are gone from `main` (still in git
under the tag `archive/v1-screener-and-backtesting`); the Pi's venvs, backtest data and stale
checkout are deleted; the Sunday NAS backup cron is gone (restic covers the database).

The first run of the new tracker listed 45 stocks for trading day 2026-12-01. Their buy
prices arrive with the 17:05 run on 2026-12-02.

Not decided yet:

- Screener ideas from the 2026-12-02 review, none of them decided: use split-adjusted bars
  for scoring (`get_stock_data` uses raw ones, so a stock that split in the last 400 days
  gets broken averages), compare each pick with SPY over the same dates, look at returns by
  score since the tracker buys the whole list regardless of score, and store the market
  direction per run.
- Placing real paper orders through Alpaca (`execution_layer_v0_plan.md`). Deferred until
  the tracker has a few months of honest numbers.

Left on the Pi on purpose, all in `/home/rafikee`:

- `souptrader-before-pnl-rebuild-20261202.db`: the database just before the spin-off rows
  were added and the new P&L job first ran.
- `run-job.sh.before-pnl-rebuild-20261202`: the wrapper before that change.
- `dev/souptrader/logs/old/alpaca_update.log` and `summary_update.log`: what the two old
  scripts logged. The job now prints, and the wrapper keeps `logs/alpaca-update.log`.
- `souptrader-before-tracker-reset-20261201.db`: the database just before the old tracker
  tables were dropped. The only convenient copy of the old v1 and v2 signal history.
- `souptrader-pre-delete.db`: taken earlier the same day, before the old Coolify app was
  deleted. Same contents; one of the two can go.
- `crontab.before-souptrader-move-20261201`: the crontab before the jobs were switched.
- `dev/souptrader/logs/old/`: logs from the venv era, including the two months of 403s.

The old source-build Coolify app (`r92l6cqttqj95to12h0jiv0x`), its image and the GitHub push
webhook that fed it were all deleted on 2026-12-01. If that UUID shows up anywhere, it is a
stale reference.

## The website

Flask with Jinja templates, one stylesheet and one small script, no build step and no
JavaScript library. Dash was replaced on 2026-12-02. gunicorn still serves `app:server`.

| | |
|---|---|
| `src/app.py` | the routes: `/`, `/screener`, and `/screener-performance` redirecting to it |
| `src/pages/pnl.py`, `screener.py` | what each page reads from the database |
| `src/pages/formats.py` | how money, percents and dates are written |
| `src/templates/`, `src/static/style.css` | the HTML and the one stylesheet |
| `src/static/app.js` | the P&L chart (hand-drawn SVG with a hover crosshair) and auto-submitting selects |

Everything is rendered on the server and every setting is in the URL (`?period=2025&symbol=NVDA&sort=gain&page=2`),
so links and the back button work. The look is light only (Rafik does not want a dark mode)
and takes after Webull's P&L screens, which he shared as inspiration on 2026-12-02: a large
headline number, a running-total chart, coloured month tiles, gainers and losers as cards.

**Pages display, the nightly jobs compute.** If a page needs a number that is not in a
table, say so and let him decide whether a job should store it. Do not recompute profit in a
page, or there will be two versions of his P&L. Adding stored figures up is fine and is all
the P&L page does: the chart's running total of `monthly_summary`, the all-time totals across
`yearly_summary`, and the net of the trades listed.

**The one exception is the tracker's $10,000-per-stock figures on the Screener page**
(shares, value, unrealized profit, realized profit), which `src/pages/screener.py` works out
from the prices the tracker stored, as the old page did. Rafik agreed on 2026-12-02 to keep
that for now. Moving it into the tracker, so the page only reads, is future work on the
screener side.

### The P&L page (`/`), done 2026-12-02

A row of pills picks the period: All, or one year (the newest year is the default). Then:

1. "Updated ..." line from `pnl_runs`: when the nightly job last finished and whether the
   positions and cash checks passed. It turns into a warning when the last run found a
   difference, or when the newest row is over 36 hours old.
2. Realized P&L for the period, and the running total by month as a chart.
3. Month tiles with a quarter total at the end of each row. In All, year tiles instead.
4. A strip of the year's stored stats, including options, dividends and fees. In All, the
   year-by-year table.
5. Best and worst closed trades of the period, from `round_trips`.
6. Closed trades of the period, 50 a page, filtered by symbol and sorted from the URL.

**Open trades are shown nowhere on the site.** Rafik said on 2026-12-02 that what he holds
right now is private; he may share it some other way later. The data stays in `round_trips`
(status `open`), and no page may read those rows. `tests/test_pages.py` checks it. Profit
already realized on a partly sold position is still in the monthly and yearly totals.

`yearly_stock_pnl` is on no page, on purpose: it books a whole trade in the year it closed,
so its sums do not match the yearly totals. Filtering the trades by symbol answers the same
question from `round_trips`.

**`pnl_runs`** is written by `src/pnl/runlog.py` at the end of every nightly run that got
through all four steps (exit 0 or 3). A run that failed partway writes nothing, which is why
an old newest row means stale data.

### The Screener page (`/screener`), done 2026-12-02

One table, one row per stock: tonight's list joined with the tracker's hypothetical position
in that stock (`merge` in `src/pages/screener.py`). The tracker buys everything on the list
that passes the sharia check, so the list and its open positions are always nearly the same
stocks; they used to be two long tables. A tracked stock that has dropped off the list and is
waiting to be sold gets a row too. Below it, the tracker's closed trades.

- The default order is the money each position has made, best first. Rafik asked for that.
- Every column sorts: click a heading, or on a phone use the "Sort by" menu. Sorting is done
  in the browser by `app.js` on any table marked `data-sort`, from each cell's `data-v`.
- Under 1360px wide the table shows three columns (stock, score, P&L) and a tap opens a row
  to show the rest. He found a sideways-scrolling table hard to discover on his iPhone, so
  **do not go back to tables that scroll sideways**. From 1360px every column is shown.
- Stocks that fail the sharia check are behind the button (`?failed=1`), as before.
- The heading is "Rafik's Screener", with the list's date, and under that the market
  direction as a tinted card: the status in large type and a three-step scale (downtrend,
  under pressure, confirmed uptrend) with the current step filled in. He asked for it to be
  prominent. He wants no other text up there: the stock counts are gone, and
  the paragraph explaining the hypothetical $10,000 and next-open pricing sits behind
  "How these numbers work", closed until clicked.

Past lists are all kept in `screener_list`; he wants a date picker, later.

### Working on it

- **He does not want to review local builds, and he wants the agent to check its own work.**
  Run it locally, look at your own screenshots at phone and desktop width, and iterate until
  it is right. Then push, screenshot the live site to confirm, and show him that. One page
  per push.
- Every trade with its dollar amounts being on a public page is fine with him.
- Keep the rules in "What keeps the public dashboard harmless": no login, no secrets in the
  container, no writes, gunicorn, and no page that starts a process or calls a paid API. Open
  the database read-only and on each request, never at import.
- Keep it one image. A JavaScript framework with its own build would mean a second image,
  since the cron jobs run from this one.

To work on it locally, copy the database into the checkout (`*.db` is gitignored) and run
the app the way the container does:

```bash
scp baradapi:dev/souptrader/data/souptrader.db data/souptrader.db
uv run --with-requirements requirements.txt gunicorn --chdir src --bind 127.0.0.1:8061 app:server
```

Delete the copy afterwards. `uv run --with playwright` with `channel="chrome"` can take
screenshots through the Chrome installed on the Mac mini. Every deploy has a gap of about ten
seconds while Coolify swaps containers, so a 502 right after a push is not a failure.

## Design docs

`trading_engine.md` is the long-term design for a swing trading system.
`execution_layer_v0_plan.md` is an unimplemented plan for placing paper orders through
Alpaca. Neither describes code that exists yet beyond the screeners and the accounting job.
