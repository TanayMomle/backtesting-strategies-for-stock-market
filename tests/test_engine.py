import numpy as np
import pandas as pd

from engine import backtest, pick_top, sharpe, worst_fall, yearly_growth


def test_three_months_worked_out_by_hand():
    """Stocks A, B and C. Buying costs 1% and selling costs 2%."""
    returns = np.array([[0.10, -0.10, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.20]])
    a_and_b, a_and_c = np.array([[True, True, False]]), np.array([[True, False, True]])
    net = backtest([a_and_b, a_and_b, a_and_c], returns, buy_cost=0.01, sell_cost=0.02)[:, 0]
    # Month 1: buy everything, so 1% cost. A gains 10% and B loses 10%, so the total stays the same.
    assert np.isclose(net[0], 0.99 - 1)
    # Month 2: A has grown to 55% and B is 45%. Sell 5% of A and buy 5% of B to make them equal again.
    assert np.isclose(net[1], -(0.05 * 0.02 + 0.05 * 0.01))
    # Month 3: sell all of B, buy C for half the money. C gains 20%, so the total gains 10%.
    assert np.isclose(net[2], (1 - 0.5 * 0.02 - 0.5 * 0.01) * 1.10 - 1)


def test_picks_only_stocks_that_can_be_bought():
    scores = pd.DataFrame([[3.0, 9.0, 5.0, 1.0]])
    can_buy = pd.DataFrame([[True, False, True, True]])
    assert pick_top(scores, can_buy, hold=2).values.tolist() == [[True, False, True, False]]


def test_measures():
    assert np.isclose(worst_fall(np.array([0.10, -0.50, 0.20])), -0.50)
    assert np.isclose(yearly_growth(np.full(12, 0.01)), 1.01 ** 12 - 1)
    # Average 2% a month is 24% a year. Take off the 6.5% bank rate and divide by the yearly swing.
    assert np.isclose(sharpe(np.array([0.01, 0.03])), (0.24 - 0.065) / (0.01 * 12 ** 0.5))
