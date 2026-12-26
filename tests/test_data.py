import numpy as np
import pandas as pd
import pytest

from members import ALL_TICKERS, DATA, member_table
from prices import clean, load

# Falls of more than 25% in one day that really happened
REAL_FALLS = {
    "SUZLON 2008-10-24", "UNITECH 2008-10-27", "DLF 2014-10-14", "YESBANK 2018-09-21", "ZEEL 2019-01-25",
    "YESBANK 2019-04-30", "YESBANK 2020-03-06", "AXISBANK 2020-03-23", "BAJAJFINSV 2020-03-23",
    "ADANIENT 2023-02-01", "ADANIENT 2023-02-02", "INDUSINDBK 2025-03-11",
}


def test_index_always_has_50_members():
    days = pd.date_range("2005-01-01", pd.Timestamp.today())
    assert (member_table(days, ALL_TICKERS).sum(axis=1) == 50).all()


def test_members_match_official_lists():
    """24 lists published by NSE between 2006 and 2026, saved by the Internet Archive."""
    official = pd.read_csv("tests/official_lists.csv", parse_dates=["day"])
    table = member_table(pd.DatetimeIndex(official.day), ALL_TICKERS)
    for row in official.itertuples():
        assert set(table.columns[table.loc[row.day]]) == set(row.tickers.split()), row.day


def test_cleaning_repairs_known_errors():
    days = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame({"SPLIT": [100, 100, 60, 60, 66, 66], "TYPO": [10, 1, 10, 10, 11, 11.0]}, days, dtype=float)
    volumes = pd.DataFrame(5.0, days, prices.columns)
    volumes.iloc[3] = 0  # a holiday: nobody traded
    fixes = pd.DataFrame({"ticker": ["SPLIT", "TYPO"], "first_day": [days[2], days[1]],
                          "last_day": [days[2], days[1]], "fix": ["rescale", "delete"]})
    fixed, _ = clean(prices, volumes, fixes)
    assert days[3] not in fixed.index
    np.testing.assert_allclose(fixed.SPLIT, [60, 60, 60, 66, 66])
    np.testing.assert_allclose(fixed.TYPO, [10, 10, 10, 11, 11])


def test_our_index_is_close_to_the_official_one():
    """Our equal-weight index, before costs, against the yearly returns NSE published for its own."""
    check = pd.read_csv("results/nse_check.csv")
    gap = check.our_return_pct - check.nse_return_pct
    assert gap.abs().max() < 5
    assert abs(gap.mean()) < 1.5


@pytest.mark.skipif(not (DATA / "prices.csv").exists(), reason="needs the downloaded prices")
def test_big_falls_are_real():
    """Yahoo can show a company split as a crash. If this test names a new stock, read the news for that day.

    A real fall goes into REAL_FALLS above. A split or bonus goes into data/price_fixes.csv as "rescale".
    """
    prices, _ = load()
    change = prices.pct_change(fill_method=None).where(member_table(prices.index, prices.columns)).stack()
    falls = {f"{ticker} {day:%Y-%m-%d}" for day, ticker in change[change < -0.25].index}
    assert falls == REAL_FALLS
