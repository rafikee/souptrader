"""The only module that talks to finviz.

finviz has no free API. `finvizfinance` reads the public screener page, and that
page has changed under it more than once: in July 2026 the ticker cell changed
and the old library returned names like "AANET" for ANET, and in September 2026
finviz started answering the old library's requests with 403.

Everything else in the screener depends on `fetch_universe` and on nothing else
from finviz, so a different source (Finviz Elite's CSV export, for example) only
has to return the same columns from this one function.
"""

import pandas as pd
from finvizfinance.screener.overview import Overview

COLUMNS = ["Ticker", "Company", "Sector", "Industry", "Country",
           "Market Cap", "Price", "Change", "Volume"]


def fetch_universe(filters):
    """Return the stocks matching `filters` as a DataFrame with COLUMNS.

    An empty frame means finviz answered and nothing matched. Every failure
    (blocked, page layout changed, columns missing) raises, so a caller can
    never mistake "finviz is broken" for "no stocks today".
    """
    screen = Overview()
    screen.set_filter(filters_dict=filters)
    df = screen.screener_view(verbose=0)

    if df.empty:
        return pd.DataFrame(columns=COLUMNS)

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"finviz screener is missing columns {missing}; it returned {list(df.columns)}"
        )

    df = df[COLUMNS].copy()
    df["Ticker"] = df["Ticker"].astype(str).str.strip()
    return df
