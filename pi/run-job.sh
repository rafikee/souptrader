#!/bin/bash
# Runs one souptrader job on the Pi, inside the same image the dashboard runs.
#
# Installed by hand at /home/rafikee/dev/souptrader/run-job.sh and called from
# the rafikee crontab. This copy in the repo is the source; after changing it:
#   scp pi/run-job.sh baradapi:dev/souptrader/run-job.sh
#
# The dashboard container has no secrets and cannot write the database. A job
# container gets both, but only for the minute it runs: it is started as uid
# 1000 (the owner of the data files) with .env and the Google key mounted in.
#
# Exits with the job's exit code, and sends an ntfy alert when that is not 0.

set -u

JOB="${1:-}"
BASE=/home/rafikee/dev/souptrader
IMAGE=ghcr.io/rafikee/souptrader:latest
NTFY_URL_FILE=/home/rafikee/.config/souptrader/ntfy-url

case "$JOB" in
  alpaca-update) CMD='python src/alpaca_update_db.py && python src/summary_update.py' ;;
  screener)      CMD='python src/screener/main_v2.py' ;;
  *) echo "usage: $0 alpaca-update|screener" >&2; exit 2 ;;
esac

mkdir -p "$BASE/logs"
LOG="$BASE/logs/$JOB.log"
OUT="$(mktemp)"
trap 'rm -f "$OUT"' EXIT

run() {
  echo "===== $JOB started $(date) ====="
  # Coolify already pulls this tag on every deploy. Pulling here as well keeps
  # the jobs current even if a deploy was skipped, and costs nothing when the
  # image has not changed.
  docker pull -q "$IMAGE" || echo "docker pull failed, running the image already on disk"
  # The fixed name stops two runs of the same job from overlapping.
  timeout 30m docker run --rm --name "souptrader-$JOB" \
    --user 1000:1000 \
    -e TZ=America/Los_Angeles \
    -e PYTHONUNBUFFERED=1 \
    -v "$BASE/data:/app/data" \
    -v "$BASE/logs:/app/logs" \
    -v "$BASE/.env:/app/.env:ro" \
    -v "$BASE/service_account.json:/app/src/screener/service_account.json:ro" \
    "$IMAGE" sh -c "$CMD"
}

run > "$OUT" 2>&1
RC=$?

if [ "$RC" -eq 124 ]; then
  # timeout stopped the docker client, not the container.
  docker rm -f "souptrader-$JOB" >/dev/null 2>&1
  echo "Job ran longer than 30 minutes and was stopped." >> "$OUT"
fi
echo "===== $JOB finished $(date), exit code $RC =====" >> "$OUT"
echo >> "$OUT"

cat "$OUT" >> "$LOG"
# Keep the log from growing without limit.
tail -n 20000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"

if [ "$RC" -ne 0 ] && [ -s "$NTFY_URL_FILE" ]; then
  curl -fsS --max-time 15 -X POST "$(cat "$NTFY_URL_FILE")" \
    -H "Title: souptrader: $JOB failed (exit $RC)" \
    -H "Priority: high" \
    -H "Tags: rotating_light" \
    -d "$(tail -n 14 "$OUT" | cut -c1-300)" >/dev/null 2>&1 || true
fi

exit "$RC"
