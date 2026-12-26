"""Downloads daily prices from Yahoo Finance and repairs the known errors in them."""
import time

import numpy as np
import pandas as pd
import yfinance as yf

from members import ALL_TICKERS, DATA

FIRST_DAY = "2005-01-01"
ETF = "NIFTYBEES"  # a fund that copies the NIFTY 50


def download():
    """Save the closing price and the number of shares traded, per stock per day."""
    prices, volumes = {}, {}
    for attempt in range(3):  # Yahoo sometimes returns nothing for a stock, so ask again
        missing = [t for t in ALL_TICKERS + [ETF] if t not in prices]
        table = yf.download([t + ".NS" for t in missing], start=FIRST_DAY,
                            auto_adjust=True, threads=4, progress=False)
        for ticker in missing:
            close = table["Close"].get(ticker + ".NS", pd.Series(dtype=float))
            if close.notna().any():
                prices[ticker], volumes[ticker] = close, table["Volume"][ticker + ".NS"]
        time.sleep(5)
    if len(prices) < 95 or ETF not in prices:
        raise SystemExit(f"Yahoo sent only {len(prices)} stocks. Wait an hour and run this again.")
    pd.DataFrame(prices).sort_index(axis=1).to_csv(DATA / "prices.csv")
    pd.DataFrame(volumes).sort_index(axis=1).to_csv(DATA / "volumes.csv")
    missing = [t for t in ALL_TICKERS if t not in prices]
    print(f"Saved {len(prices)} stocks. Yahoo has no prices for:", ", ".join(missing))


def clean(prices, volumes, fixes):
    """Remove fake trading days and wrong prices, then undo jumps that were not real gains or losses."""
    # Yahoo fills some market holidays with copied prices. On a real day most stocks trade.
    real_day = (volumes > 0).sum(axis=1) > prices.notna().sum(axis=1) / 2
    prices, volumes = prices[real_day].copy(), volumes[real_day]
    fixes = fixes[fixes.ticker.isin(prices.columns)]

    for fix in fixes[fixes.fix == "delete"].itertuples():
        prices.loc[fix.first_day:fix.last_day, fix.ticker] = np.nan
    prices = prices.ffill()  # a stock that does not trade keeps its last price

    # When a company splits in two, its price drops but the owner also gets shares of the
    # new company. Scaling the older prices makes that day's change zero.
    for fix in fixes[fixes.fix == "rescale"].itertuples():
        older = prices.index < fix.first_day
        if older.any() and not older.all():
            before, after = prices.loc[older, fix.ticker].iloc[-1], prices.loc[~older, fix.ticker].iloc[0]
            prices.loc[older, fix.ticker] *= after / before
    return prices, volumes


def load():
    """Read the saved prices (downloading them the first time) and return them cleaned."""
    if not (DATA / "prices.csv").exists():
        download()
    prices, volumes = (pd.read_csv(DATA / name, index_col=0, parse_dates=True)
                       for name in ("prices.csv", "volumes.csv"))
    return clean(prices, volumes, pd.read_csv(DATA / "price_fixes.csv", parse_dates=["first_day", "last_day"]))


if __name__ == "__main__":
    download()
