# souptrader

Two halves that share one repo, one container image and one SQLite database on the baradapi
Pi (`ssh baradapi`):

1. **The dashboard**, a Dash app at **https://trade.barada.dev**. It is public on purpose and
   has no login. It runs in a container on the Pi through Coolify.
2. **Two cron jobs** on the Pi that update the database and run the stock screener. They run
   the same image as the dashboard, in short-lived containers.

Edit code in this checkout on the Mac mini and deploy from here. **There is no checkout on
the Pi any more**, so there is nothing to edit there.

## Dashboard: `git push` to `main` is the deploy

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

- **No secrets in the container.** No `.env`, no `service_account.json`, no API keys in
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
| 01:00 daily | `run-job.sh alpaca-update` | `src/alpaca_update_db.py` then `src/summary_update.py`: pulls fills, fees and transfers from Alpaca, rebuilds the summary tables |
| 17:05 Mon–Fri | `run-job.sh screener` | `src/screener/main_v2.py`: CANSLIM screen → Google Sheet + tracker tables |

`/home/rafikee/dev/souptrader/run-job.sh` on the Pi is a hand-installed copy of
[`pi/run-job.sh`](pi/run-job.sh). After changing it: `scp pi/run-job.sh
baradapi:dev/souptrader/run-job.sh`. It pulls `:latest`, then runs the job with
`--user 1000:1000` and these mounted in: `data/`, `logs/`, `.env` (read-only) and
`service_account.json` (read-only). That is the only moment the secrets are inside a
container, and it is never the dashboard's container.

```bash
ssh baradapi '~/dev/souptrader/run-job.sh screener; echo exit $?'   # run one now (safe to repeat)
ssh baradapi 'tail -30 ~/dev/souptrader/logs/screener.log'
ssh baradapi 'tail -30 ~/dev/souptrader/logs/alpaca-update.log'
```

**A failed job sends an ntfy alert** (same topic as the restic jobs; the URL is in
`~/.config/souptrader/ntfy-url` on the Pi) and the wrapper exits with the job's exit code.
Proven end to end on 2026-12-01 with a job that exits 3. For this to keep working, the
Python scripts must exit non-zero when they fail: do not go back to catching an exception
and returning a string. A successful run sends nothing, and nothing notices a job that never
started.

`~/dev/souptrader` on the Pi is a plain directory, and these exist only there: `data/souptrader.db`,
`.env` (live Alpaca keys), `service_account.json` (Google Sheets), `logs/`. The Pi's nightly
restic backup covers `/home/rafikee/dev`, so they are backed up.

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

When it breaks: check for a newer `finvizfinance` first. The paid fallback is Finviz Elite's
CSV export, which would be a change inside `fetch_universe` only. Decided on 2026-12-01 not
to pay for it yet.

**The tracker prices trades at the next trading day's open**
(`src/screener/tracker.py`). The screener runs after the close, so a stock is bought at the
next open after it first appears on the list and sold at the next open after it drops off.
A signal is therefore pending for one day on each side, until the next evening's run reads
that morning's open from Alpaca (SIP feed, split-adjusted). The run date is the date of the
last SPY bar, not the clock, so holiday runs and reruns are harmless.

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
  left out. If that API is down every stock comes back `UNKNOWN`, which counts as tracked,
  so the tracker would buy the normally excluded ones for a day.
- The Google Sheet is still written with the full list, as before.

## Where things stand (2026-12-01)

Done today: the dashboard is on the GHCR pipeline and hardened; the jobs run from the image;
the screener works again; the tracker was rebuilt and restarted; failures alert; the v1
screener, `src/backtesting/` and the old wrapper scripts are gone from `main` (still in git
under the tag `archive/v1-screener-and-backtesting`); the Pi's venvs, backtest data and stale
checkout are deleted; the Sunday NAS backup cron is gone (restic covers the database).

The first run of the new tracker listed 45 stocks for trading day 2026-12-01. Their buy
prices arrive with the 17:05 run on 2026-12-02.

Not decided yet:

- Whether to add an Uptime Kuma push monitor for "the job never ran". Today only a job that
  runs and fails is noticed.
- Placing real paper orders through Alpaca (`execution_layer_v0_plan.md`). Deferred until
  the tracker has a few months of honest numbers.

Left on the Pi on purpose, all in `/home/rafikee`:

- `souptrader-before-tracker-reset-20261201.db`: the database just before the old tracker
  tables were dropped. The only convenient copy of the old v1 and v2 signal history.
- `souptrader-pre-delete.db`: taken earlier the same day, before the old Coolify app was
  deleted. Same contents; one of the two can go.
- `crontab.before-souptrader-move-20261201`: the crontab before the jobs were switched.
- `dev/souptrader/logs/old/`: logs from the venv era, including the two months of 403s.

The old source-build Coolify app (`r92l6cqttqj95to12h0jiv0x`), its image and the GitHub push
webhook that fed it were all deleted on 2026-12-01. If that UUID shows up anywhere, it is a
stale reference.

## Design docs

`trading_engine.md` is the long-term design for a swing trading system.
`execution_layer_v0_plan.md` is an unimplemented plan for placing paper orders through
Alpaca. Neither describes code that exists yet beyond the screeners and the accounting job.
