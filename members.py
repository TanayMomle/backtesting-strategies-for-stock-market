"""Which 50 companies were in the NIFTY 50 on each day since 2005."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
MEMBERS = pd.read_csv(DATA / "members.csv", parse_dates=["joined", "left"])
ALL_TICKERS = sorted(MEMBERS.ticker.unique())
TODAY = sorted(MEMBERS.ticker[MEMBERS.left.isna()])


def member_table(days, tickers):
    """One row per day, one column per stock. True means the stock was in the index that day."""
    table = pd.DataFrame(False, index=days, columns=tickers)
    for stint in MEMBERS.itertuples():
        if stint.ticker in table:
            last_day = None if pd.isna(stint.left) else stint.left - pd.Timedelta(days=1)
            table.loc[stint.joined:last_day, stint.ticker] = True
    return table
