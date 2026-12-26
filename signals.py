"""Describes every stock at the end of every month with eight signals, using past prices only."""
import pandas as pd

YEAR, HALF_YEAR, MONTH = 252, 126, 21  # counted in trading days

SIGNALS = {
    "momentum_12m": "Price rise over the past year, leaving out the last month",
    "momentum_6m": "Price rise over the past six months, leaving out the last month",
    "last_month": "Price rise over the last month",
    "near_high": "Price now, compared with the highest price of the past year",
    "volatility": "How much the price jumps from day to day, over the past year",
    "biggest_day": "The largest one-day rise in the last month",
    "beta": "How strongly the stock moves when the whole group moves",
    "volume_trend": "Shares traded per day in the last month, compared with the past year",
}


def signal_tables(prices, volumes, is_member):
    """The raw value of each signal for every day and stock."""
    daily = prices.pct_change(fill_method=None)
    group = daily.where(is_member).mean(axis=1)
    year = dict(window=YEAR, min_periods=200)
    month = dict(window=MONTH, min_periods=15)
    return {
        "momentum_12m": prices.shift(MONTH) / prices.shift(YEAR) - 1,
        "momentum_6m": prices.shift(MONTH) / prices.shift(HALF_YEAR) - 1,
        "last_month": prices / prices.shift(MONTH) - 1,
        "near_high": prices / prices.rolling(**year).max(),
        "volatility": daily.rolling(**year).std(),
        "biggest_day": daily.rolling(**month).max(),
        "beta": daily.apply(lambda stock: stock.rolling(**year).cov(group)).div(group.rolling(**year).var(), axis=0),
        "volume_trend": volumes.rolling(**month).mean() / volumes.rolling(**year).mean(),
    }


def rank_scale(table):
    """Turn each month's values into ranks: the lowest stock gets -1, the highest 1, unknown 0."""
    ranks = table.rank(axis=1)
    return ((ranks - 1).div(table.count(axis=1) - 1, axis=0) * 2 - 1).fillna(0)


def build_rows(prices, volumes, is_member, first_month="2006-01"):
    """One row per stock per month: the signals known that evening, and what happened next.

    We decide after the market closes on the last trading day of a month, buy one trading
    day later, and sell on the first trading day of the month after.
    """
    days = prices.index.to_series().groupby(prices.index.to_period("M"))
    decided, bought = days.max().iloc[:-1], days.min().iloc[1:]
    keep = decided.index >= first_month
    decided, bought = pd.DatetimeIndex(decided[keep]), pd.DatetimeIndex(bought[keep])

    buy_price = prices.loc[bought].set_axis(decided)
    next_return = buy_price.shift(-1) / buy_price - 1
    can_buy = is_member.loc[decided] & buy_price.notna()

    rows = pd.DataFrame({name: rank_scale(table.loc[decided].where(can_buy)).stack()
                         for name, table in signal_tables(prices, volumes, is_member).items()})
    rows["next_return"] = next_return.stack()
    middle = next_return.where(can_buy).median(axis=1)
    rows["beat_middle"] = next_return.gt(middle, axis=0).stack()
    rows = rows[can_buy.stack()].rename_axis(["decided_on", "ticker"])

    when = rows.index.get_level_values("decided_on")
    buy_day = pd.Series(bought, decided)
    rows["bought_on"] = when.map(buy_day)
    rows["known_on"] = when.map(buy_day.shift(-1))  # the day we sell and the result is known
    rows["year"] = rows.bought_on.dt.year
    return rows
