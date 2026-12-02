FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

# uid 1000 matches the owner of the data files on the Pi.
RUN useradd --uid 1000 --create-home app
USER app

EXPOSE 8050

# gunicorn, not `python src/app.py`: the dev server's debugger must not be public.
CMD ["gunicorn", "--chdir", "src", "--bind", "0.0.0.0:8050", "--workers", "2", "app:server"]
