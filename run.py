"""Runs the whole study and saves the numbers that the web page shows.

    python run.py            use the saved prices
    python run.py --refresh  download new prices first
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from engine import HOLD, backtest, pick_top, sharpe, worst_fall, yearly_growth
from luck import MONKEYS, allow_for_tries, chance_of_luck, extra_return_range, run_monkeys, verdict
from members import ALL_TICKERS, DATA, MEMBERS, TODAY, member_table
from models import FIRST_TEST_YEAR, MODELS, score, train, walk_forward
from prices import ETF, download, load
from signals import SIGNALS, build_rows

RESULTS = DATA.parent / "results"

# name: (signal, direction). +1 buys the stocks with the highest value, -1 the lowest.
RULES = {"Momentum": ("momentum_12m", 1), "Low volatility": ("volatility", -1), "Buy the dip": ("last_month", -1)}


def exam_rows(rows):
    """The months we test on: from the first test year up to the last month with a known result."""
    return rows[(rows.year >= FIRST_TEST_YEAR) & rows.known_on.notna()]


def run_strategy(scores, returns, hold=HOLD, **costs):
    """What the strategy owned each month, and its monthly returns after costs."""
    own = pick_top(scores.unstack().reindex_like(returns), returns.notna(), hold)
    return own, backtest(own.values[:, None, :], returns.values, **costs)[:, 0]


def hold_everything(returns, **costs):
    return backtest(returns.notna().values[:, None, :], returns.values, **costs)[:, 0]


def measure(net):
    return {"growth": yearly_growth(net), "volatility": net.std() * np.sqrt(12),
            "sharpe": sharpe(net), "worst_fall": worst_fall(net)}


def compare_with_luck(strategies, returns, hold_all, months):
    """Put every strategy next to random monkeys and next to holding every stock."""
    can_buy = returns.notna().values
    with ThreadPoolExecutor(4) as pool:  # four strategies at a time, to save waiting
        groups = list(pool.map(lambda own_net: run_monkeys(own_net[0].values, can_buy, returns.values),
                               strategies.values()))
    summary, bands, bars = [], [], []
    for (name, (own, net)), (monkeys, monkey_sharpes) in zip(strategies.items(), groups):
        chance = chance_of_luck(sharpe(net), monkey_sharpes)
        corrected = allow_for_tries(chance, len(strategies))
        extra, low, high = extra_return_range(net, hold_all)
        summary.append({"strategy": name, **measure(net),
                        "swapped_per_month": (own.values[1:] & ~own.values[:-1]).sum(axis=1).mean(),
                        "extra": extra, "extra_low": low, "extra_high": high, "chance_of_luck": chance,
                        "corrected_chance": corrected, "verdict": verdict(corrected, low)})
        value = np.percentile(100 * np.cumprod(1 + monkeys, axis=0), [5, 50, 95], axis=1).T
        bands.append(pd.DataFrame(value, months, ["low", "middle", "high"]).assign(strategy=name))
        count, edge = np.histogram(monkey_sharpes, bins=50)
        bars.append(pd.DataFrame({"strategy": name, "from": edge[:-1], "to": edge[1:], "monkeys": count}))
    return pd.DataFrame(summary), pd.concat(bands).rename_axis("month").reset_index(), pd.concat(bars)


def grade_models(rows, forecasts):
    """How often each model was right per year, and how much it relies on each signal."""
    grades, reliance = [], []
    for name, (table, chosen) in forecasts.items():
        table = table[rows.known_on[table.index].notna()]
        right, year = rows.beat_middle[table.index], rows.year[table.index]
        for one_year in year.unique():
            now = year == one_year
            grades.append({"model": name, "year": one_year, "auc": roc_auc_score(right[now], table.score[now]),
                           "accuracy": ((table.score[now] > 0.5) == right[now]).mean(), "version": chosen[one_year]})
        full = roc_auc_score(right, table.score)
        reliance += [{"model": name, "signal": s, "auc_lost": full - roc_auc_score(right, table[s])} for s in SIGNALS]
    return pd.DataFrame(grades), pd.DataFrame(reliance)


def show_mistakes(prices, volumes, rows, returns, strategies, hold_all):
    """Repeat four results with a well-known mistake in each, to see how much it flatters them."""
    winners = pd.DataFrame({ticker: ticker in TODAY for ticker in prices}, index=prices.index)
    winner_rows = exam_rows(build_rows(prices, volumes, winners))
    winner_returns = winner_rows.next_return.unstack()
    exam = exam_rows(rows)
    cheat = pd.Series(score(train(MODELS["Random forest"][-1], exam), exam), exam.index)
    cases = [
        ("Used today's list of companies", "Hold everything",
         hold_all, hold_everything(winner_returns)),
        ("Used today's list of companies", "Momentum",
         strategies["Momentum"][1], run_strategy(winner_rows.momentum_12m, winner_returns)[1]),
        ("Tested on the training months", "Random forest",
         strategies["Random forest"][1], run_strategy(cheat, returns)[1]),
        ("Left out the costs", "Buy the dip",
         strategies["Buy the dip"][1], run_strategy(-exam.last_month, returns, buy_cost=0, sell_cost=0)[1]),
    ]
    return pd.DataFrame([{"mistake": mistake, "strategy": name, "honest": yearly_growth(honest),
                          "with_mistake": yearly_growth(flattered)} for mistake, name, honest, flattered in cases])


def try_other_sizes(scores, returns, hold_all):
    """Does the answer change if we own 5, 15 or 20 stocks? This never decides what we report as the result."""
    table = []
    for name, one in scores.items():
        for hold in (5, 10, 15, 20):
            extra, low, high = extra_return_range(run_strategy(one, returns, hold)[1], hold_all)
            table.append({"strategy": name, "stocks_held": hold, "extra": extra, "extra_low": low, "extra_high": high})
    return pd.DataFrame(table)


def check_against_nse(returns, months):
    """Our own equal-weight index before costs, next to the yearly returns NSE published for its index."""
    ours = pd.Series(hold_everything(returns, buy_cost=0, sell_cost=0), months)
    check = pd.read_csv(DATA / "nse_equal_weight.csv", index_col="year")
    check["our_return_pct"] = ((1 + ours).groupby(months.year).prod() - 1) * 100
    return check.reset_index()


def main():
    started = time.time()
    if "--refresh" in sys.argv:
        download()
    prices, volumes = load()
    rows = build_rows(prices, volumes, member_table(prices.index, prices.columns))
    exam = exam_rows(rows)
    returns = exam.next_return.unstack()  # months x stocks, blank where a stock could not be bought
    trades = exam.groupby("decided_on")[["bought_on", "known_on"]].first()
    months = pd.DatetimeIndex(trades.bought_on).to_period("M").to_timestamp()

    print("Training the models, one to three minutes...")
    training = time.time()
    with ThreadPoolExecutor(4) as pool:
        forecasts = dict(zip(MODELS, pool.map(lambda versions: walk_forward(rows, versions), MODELS.values())))
    times = sum(len(versions) + 1 for versions in MODELS.values()) * exam.year.nunique()
    print(f"Trained {times} times in {time.time() - training:.0f} seconds.")

    scores = {name: rows[signal] * direction for name, (signal, direction) in RULES.items()}
    scores |= {name: table.score for name, (table, _) in forecasts.items()}
    strategies = {name: run_strategy(one, returns) for name, one in scores.items()}
    hold_all = hold_everything(returns)
    fund = prices.loc[trades.known_on, ETF].values / prices.loc[trades.bought_on, ETF].values - 1

    print(f"Comparing each strategy with {MONKEYS:,} random monkeys...")
    summary, bands, bars = compare_with_luck(strategies, returns, hold_all, months)
    others = pd.DataFrame([{"strategy": "Hold everything", **measure(hold_all)},
                           {"strategy": "NIFTY 50 fund", **measure(fund)}])
    nets = {name: net for name, (_, net) in strategies.items()} | {"Hold everything": hold_all, "NIFTY 50 fund": fund}
    growth = pd.DataFrame({name: 100 * np.cumprod(1 + net) for name, net in nets.items()}, months)
    grades, reliance = grade_models(rows, forecasts)

    members = member_table(returns.index, ALL_TICKERS)
    tables = {
        "strategies": pd.concat([summary, others]),
        "growth": growth.rename_axis("month").reset_index(),
        "monkey_growth": bands,
        "monkey_sharpe": bars,
        "model_grades": grades,
        "model_signals": reliance,
        "mistakes": show_mistakes(prices, volumes, rows, returns, strategies, hold_all),
        "other_sizes": try_other_sizes(scores, returns, hold_all),
        "nse_check": check_against_nse(returns, months),
    }
    RESULTS.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6g")
    info = {
        "first_month": f"{months[0]:%B %Y}", "last_month": f"{months[-1]:%B %Y}", "months": len(months),
        "monkeys": MONKEYS, "stocks_held": HOLD,
        "missing_share": float(1 - returns.notna().values.sum() / members.values.sum()),
        "missing_companies": sorted(MEMBERS[MEMBERS.ticker.isin(members.columns[members.any()].difference(prices.columns))]
                                    .company.unique()),
    }
    (RESULTS / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(summary.set_index("strategy")[["growth", "extra", "extra_low", "extra_high", "corrected_chance", "verdict"]]
          .round(3).to_string())
    print(f"\nHold everything grew {yearly_growth(hold_all):.1%} a year, the NIFTY 50 fund {yearly_growth(fund):.1%}.")
    print(f"Last index change on file: {MEMBERS.joined.max():%d %B %Y}. NSE reviews the list every March and September.")
    print(f"Saved to the results folder in {time.time() - started:.0f} seconds. Now run: streamlit run app.py")


if __name__ == "__main__":
    main()
