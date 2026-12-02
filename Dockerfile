FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

# Deliberately NOT uid 1000, which owns the data files on the Pi. Coolify has no
# read-only mount option, so file permissions are what keep the dashboard from
# writing: as "other" it can read data/souptrader.db (0644) and nothing more.
# Jobs that need to write run the same image with --user 1000:1000.
RUN useradd --uid 10001 --create-home app
USER app

EXPOSE 8050

# gunicorn, not `python src/app.py`: the dev server's debugger must not be public.
CMD ["gunicorn", "--chdir", "src", "--bind", "0.0.0.0:8050", "--workers", "2", "app:server"]
