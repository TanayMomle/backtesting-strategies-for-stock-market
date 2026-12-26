import numpy as np
import pandas as pd
import pytest

from signals import build_rows, rank_scale, signal_tables


def test_signals_match_their_formulas(fake_market):
    """Work out one stock on one day with plain NumPy and compare."""
    prices, volumes, members = fake_market
    day, stock = 700, 3
    price, volume = prices.values[:, stock], volumes.values[:, stock]
    changes = prices.values[1:] / prices.values[:-1] - 1  # changes[i] is the move from day i to day i + 1
    year, month = changes[day - 252:day], changes[day - 21:day]
    group = year.mean(axis=1)
    expected = {
        "momentum_12m": price[day - 21] / price[day - 252] - 1,
        "momentum_6m": price[day - 21] / price[day - 126] - 1,
        "last_month": price[day] / price[day - 21] - 1,
        "near_high": price[day] / price[day - 251:day + 1].max(),
        "volatility": year[:, stock].std(ddof=1),
        "biggest_day": month[:, stock].max(),
        "beta": np.cov(year[:, stock], group)[0, 1] / group.var(ddof=1),
        "volume_trend": volume[day - 20:day + 1].mean() / volume[day - 251:day + 1].mean(),
    }
    tables = signal_tables(prices, volumes, members)
    assert {name: table.iloc[day, stock] for name, table in tables.items()} == pytest.approx(expected)


def test_ranks_run_from_minus_one_to_one():
    assert rank_scale(pd.DataFrame([[10.0, 30.0, 20.0, np.nan]])).values.tolist() == [[-1, 1, 0, 0]]


def test_buys_one_day_after_deciding_and_sells_a_month_later(fake_market):
    prices, volumes, members = fake_market
    rows = build_rows(prices, volumes, members, "2016-02")
    row = rows.loc[("2016-05-31", "S03")]
    assert (str(row.bought_on.date()), str(row.known_on.date())) == ("2016-06-01", "2016-07-01")
    assert np.isclose(row.next_return, prices.S03["2016-07-01"] / prices.S03["2016-06-01"] - 1)
    month = rows.loc["2016-05-31"]
    assert (month.beat_middle == (month.next_return > month.next_return.median())).all()
