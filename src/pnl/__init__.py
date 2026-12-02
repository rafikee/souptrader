"""The nightly profit-and-loss job: sync from Alpaca, rebuild the summary tables,
then check the database's positions against Alpaca's.

Run it with `python -m src.pnl.nightly` from the project root.
"""
