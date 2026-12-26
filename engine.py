"""The backtest: scores become portfolios, and portfolios become monthly returns after costs."""
import numpy as np

HOLD = 10  # stocks owned at any time

# Share of the traded money lost each time. Taxes and fees are NSE's 2026 rates: 0.119% to buy
# (0.1% transaction tax, 0.015% stamp duty, small exchange fees) and 0.104% to sell.
# The extra 0.1% covers slippage: the real price is a bit worse than the closing price.
BUY_COST = 0.00119 + 0.001
SELL_COST = 0.00104 + 0.001

CASH_RATE = 0.065  # yearly interest of a safe deposit, about the average since 2011


def pick_top(scores, can_buy, hold=HOLD):
    """True for the stocks with the highest scores in each month."""
    return scores.where(can_buy).rank(axis=1, ascending=False, method="first") <= hold


def backtest(picks, returns, buy_cost=BUY_COST, sell_cost=SELL_COST):
    """Monthly returns after costs, one column per portfolio.

    `picks` gives one table per month (portfolios x stocks, True = owned) and `returns` has the
    stock returns (months x stocks). The money is split equally between the owned stocks.
    """
    net, weights = [], 0
    for own, month in zip(picks, np.nan_to_num(returns)):
        target = own / own.sum(axis=1, keepdims=True)
        trade = target - weights
        cost = buy_cost * trade.clip(min=0).sum(axis=1) - sell_cost * trade.clip(max=0).sum(axis=1)
        gross = target @ month
        net.append((1 - cost) * (1 + gross) - 1)
        weights = target * (1 + month) / (1 + gross)[:, None]  # winners grow into a bigger share
    return np.array(net)


def sharpe(returns):
    """Yearly return above the bank rate, divided by how bumpy the ride was."""
    return (returns.mean(axis=0) * 12 - CASH_RATE) / (returns.std(axis=0) * np.sqrt(12))


def yearly_growth(returns):
    return np.prod(1 + returns, axis=0) ** (12 / len(returns)) - 1


def worst_fall(returns):
    """The largest drop from a high point to a later low point, measured at month ends."""
    value = np.concatenate([np.ones((1, *returns.shape[1:])), np.cumprod(1 + returns, axis=0)])
    return (value / np.maximum.accumulate(value, axis=0) - 1).min(axis=0)
