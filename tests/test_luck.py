import numpy as np
import pandas as pd

from engine import backtest, pick_top, sharpe
from luck import allow_for_tries, chance_of_luck, extra_return_range, monkey_picks, run_monkeys, verdict

MONTHS, STOCKS = 180, 50
RETURNS = np.random.default_rng(3).normal(0.01, 0.08, (MONTHS, STOCKS))
CAN_BUY = np.ones((MONTHS, STOCKS), dtype=bool)


def strategy(skill, seed=0):
    """Picks 10 stocks from a mix of pure noise and a peek at the real answer."""
    noise = np.random.default_rng(seed).normal(0, 1, RETURNS.shape)
    return pick_top(pd.DataFrame(noise + skill * RETURNS / 0.08), pd.DataFrame(CAN_BUY)).values


def chance(own, monkeys=400):
    mine = sharpe(backtest(own[:, None, :], RETURNS))[0]
    return chance_of_luck(mine, run_monkeys(own, CAN_BUY, RETURNS, monkeys)[1])


def test_random_strategies_do_not_look_skilled():
    chances = np.array([chance(strategy(skill=0, seed=s)) for s in range(40)])
    assert 0.35 < chances.mean() < 0.65
    assert (chances < 0.05).mean() < 0.15


def test_real_skill_is_found():
    assert chance(strategy(skill=0.2)) < 0.01


def test_monkeys_play_by_the_same_rules():
    can_buy = CAN_BUY.copy()
    can_buy[:, 45:] = False
    own = strategy(skill=0) & can_buy
    picks = np.array(list(monkey_picks(own, can_buy, monkeys=50)))
    assert not picks[:, :, 45:].any()
    np.testing.assert_array_equal(picks.sum(axis=2), np.repeat(own.sum(axis=1)[:, None], 50, axis=1))
    kept_by_me = (own[1:] & own[:-1]).sum(axis=1)
    np.testing.assert_array_equal((picks[1:] & picks[:-1]).sum(axis=2), np.repeat(kept_by_me[:, None], 50, axis=1))


def test_trying_more_strategies_raises_the_bar():
    assert np.isclose(allow_for_tries(0.05, 1), 0.05)
    assert allow_for_tries(0.05, 7) > 0.30


def test_extra_return_range():
    hold_all = RETURNS.mean(axis=1)
    middle, low, high = extra_return_range(hold_all + 0.01, hold_all)
    np.testing.assert_allclose([middle, low, high], 0.12)


def test_a_strategy_must_pass_both_tests():
    assert verdict(corrected_chance=0.01, low=0.01) == "Passed both tests"
    assert verdict(corrected_chance=0.01, low=-0.01) != "Passed both tests"
    assert verdict(corrected_chance=0.20, low=0.01) == "Could be luck"
