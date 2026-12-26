"""Checks whether a result could be plain luck.

The pass mark was written down before any strategy was tested. A strategy passes only if
1. fewer than 5% of lucky guessers would do this well, after allowing for how many strategies we tried, and
2. its extra return over simply holding every stock is above zero across the whole 95% range.
"""
import numpy as np

from engine import backtest, sharpe

MONKEYS = 10_000


def lowest(values, count):
    """True for the `count` smallest values in each row."""
    picked = np.zeros(values.shape, dtype=bool)
    if count:
        np.put_along_axis(picked, np.argpartition(values, count - 1, axis=1)[:, :count], True, axis=1)
    return picked


def monkey_picks(own, can_buy, monkeys=MONKEYS, seed=0):
    """Portfolios picked at random, one table per month.

    Every monkey owns as many stocks as the strategy and keeps as many of them from month to
    month, so it pays about the same trading costs. Only the choice of stocks is random.
    """
    rng = np.random.default_rng(seed)
    held = np.zeros((monkeys, own.shape[1]), dtype=bool)
    before = np.zeros(own.shape[1], dtype=bool)
    for mine, buyable in zip(own, can_buy):
        columns = np.flatnonzero(buyable)
        luck = rng.random((monkeys, len(columns)))
        was_held = held[:, columns]
        kept = was_held & lowest(np.where(was_held, luck, 2), (mine & before).sum())
        # Kept stocks come first, then new ones. Dropped stocks come back only if nothing else is left.
        now = lowest(luck - kept + (was_held & ~kept), mine.sum())
        held = np.zeros_like(held)
        held[:, columns] = now
        before = mine
        yield held


def chance_of_luck(mine, monkeys):
    """The share of monkeys that did at least as well as the strategy."""
    return (1 + (monkeys >= mine).sum()) / (1 + len(monkeys))


def allow_for_tries(chance, tries):
    """The chance that the best of several lucky guessers does this well (Sidak correction)."""
    return 1 - (1 - chance) ** tries


def extra_return_range(mine, hold_all, block=12, repeats=10_000, seed=0):
    """Extra yearly return over holding every stock, with its 95% range.

    We rebuild history many times from random 12-month blocks. Whole blocks keep good and bad
    streaks together.
    """
    extra = np.asarray(mine) - np.asarray(hold_all)
    months = len(extra)
    starts = np.random.default_rng(seed).integers(months, size=(repeats, -(-months // block), 1))
    picks = (starts + np.arange(block)).reshape(repeats, -1)[:, :months] % months
    return extra.mean() * 12, *np.percentile(extra[picks].mean(axis=1) * 12, [2.5, 97.5])


def verdict(corrected_chance, low):
    if corrected_chance >= 0.05:
        return "Could be luck"
    return "Passed both tests" if low > 0 else "Better picks than luck, extra profit not proven"


def run_monkeys(own, can_buy, returns, monkeys=MONKEYS, seed=0):
    """Monthly returns after costs for every monkey, and each monkey's Sharpe ratio."""
    net = backtest(monkey_picks(own, can_buy, monkeys, seed), returns)
    return net, sharpe(net)
