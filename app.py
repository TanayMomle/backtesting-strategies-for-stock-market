"""The web page. It only reads the results folder, so opening it needs no prices and no training."""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from signals import SIGNALS

RESULTS = Path(__file__).parent / "results"
BLUE, ORANGE, GRAY = "#338ced", "#e76624", "#8c929c"  # readable on light and dark, and for colour-blind people


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


info = json.loads((RESULTS / "info.json").read_text(encoding="utf-8"))
strategies = read("strategies").set_index("strategy")
tested = strategies.dropna(subset="verdict")


def results_table():
    chance, low, high = strategies.corrected_chance, strategies.extra_low, strategies.extra_high
    tick = {True: "✓ ", False: "✗ "}
    table = pd.DataFrame({
        "Growth a year": strategies.growth.map("{:.1%}".format),
        "Worst fall": strategies.worst_fall.map("{:.0%}".format),
        "Test 1: chance of luck": (chance < 0.05).map(tick) + chance.map("{:.1%}".format),
        "Test 2: extra return a year":
            (low > 0).map(tick) + low.map("{:.1%}".format) + " to " + high.map("{:.1%}".format),
        "Result": strategies.verdict,
    })
    table.loc[strategies.verdict.isna(), table.columns[2:]] = ""  # the two rows to compare with are not tested
    return table.rename_axis("Strategy")


def colours(names, shades):
    return alt.Color("line:N", scale=alt.Scale(domain=names, range=shades),
                     legend=alt.Legend(title=None, orient="top", direction="vertical", symbolOpacity=1))


def growth_chart(name):
    """What 100 rupees became, on top of the area where 90% of the monkeys ended up."""
    monkeys = read("monkey_growth").query("strategy == @name").assign(line="9 in 10 monkeys")
    growth = read("growth")[["month", name, "Hold everything"]]
    month = alt.X("month:T", title=None)
    colour = colours([name, "Hold everything", "9 in 10 monkeys"], [BLUE, ORANGE, GRAY])
    band = alt.Chart(monkeys).mark_area(opacity=0.3).encode(
        x=month, y=alt.Y("low:Q", title="Value of ₹100"), y2="high:Q", color=colour)
    lines = alt.Chart(growth.melt("month", var_name="line")).mark_line(strokeWidth=2).encode(
        x=month, y="value:Q", color=colour)
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["month"], empty=False)
    pointer = alt.Chart(growth.merge(monkeys, on="month")).mark_rule(color=GRAY).encode(
        x=month, opacity=alt.when(nearest).then(alt.value(1)).otherwise(alt.value(0)),
        tooltip=[alt.Tooltip("month:T", format="%B %Y", title="Month"), alt.Tooltip(f"{name}:Q", format=",.0f"),
                 alt.Tooltip("Hold everything:Q", format=",.0f"),
                 alt.Tooltip("middle:Q", format=",.0f", title="Middle monkey")]).add_params(nearest)
    return (band + lines + pointer).properties(height=420)


def monkey_chart(name):
    """How the monkeys scored, with a line for the strategy."""
    bars = alt.Chart(read("monkey_sharpe").query("strategy == @name")).mark_bar(color=GRAY, binSpacing=2).encode(
        x=alt.X("from:Q", bin="binned", title="Sharpe ratio (return for the risk taken)"), x2="to:Q",
        y=alt.Y("monkeys:Q", title="Number of monkeys"),
        tooltip=[alt.Tooltip("from:Q", format=".2f"), alt.Tooltip("to:Q", format=".2f"), "monkeys:Q"])
    mine = alt.Chart(pd.DataFrame({"name": [name], "sharpe": [strategies.sharpe[name]]})).encode(
        x="sharpe:Q", tooltip=["name:N", alt.Tooltip("sharpe:Q", format=".2f")])
    label = mine.mark_text(fontWeight="bold", color=GRAY).encode(y=alt.value(-8), text="name:N")
    return bars + mine.mark_rule(color=BLUE, strokeWidth=3) + label


def accuracy_chart(name):
    """The share of right answers in each year. The dashed line is a coin toss."""
    zoomed = alt.Scale(domain=[0.4, 0.6])
    line = alt.Chart(read("model_grades").query("model == @name"), title=name).mark_line(
        color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(color=BLUE, size=50)).encode(
        x=alt.X("year:Q", title=None, axis=alt.Axis(format="d", tickCount=4), scale=alt.Scale(zero=False)),
        y=alt.Y("accuracy:Q", title=None, axis=alt.Axis(format="%", tickCount=4), scale=zoomed),
        tooltip=["year:Q", alt.Tooltip("accuracy:Q", format=".1%"), alt.Tooltip("auc:Q", format=".3f", title="AUC")])
    coin = alt.Chart(pd.DataFrame({"accuracy": [0.5]})).mark_rule(color=GRAY, strokeDash=[6, 4])
    return coin.encode(y=alt.Y("accuracy:Q", scale=zoomed)) + line


def signal_chart():
    table = read("model_signals").groupby("signal", as_index=False).auc_lost.mean()
    table["points"], table["meaning"] = table.auc_lost * 100, table.signal.map(SIGNALS)
    table["signal"] = table.signal.str.replace("_", " ")
    return alt.Chart(table).mark_bar(color=BLUE, size=16, cornerRadiusEnd=4).encode(
        x=alt.X("points:Q", title="AUC points lost when the signal is scrambled"),
        y=alt.Y("signal:N", title=None, sort="-x"),
        tooltip=["signal:N", "meaning:N", alt.Tooltip("points:Q", format=".2f")])


def mistakes_chart(mistakes):
    """Two dots per row: the honest growth, and the growth with the mistake."""
    names = {"honest": "Honest test", "with_mistake": "With the mistake"}
    table = mistakes.assign(row=mistakes.mistake + "|" + mistakes.strategy)
    row = alt.Y("row:N", title=None, sort=None, scale=alt.Scale(padding=0.6),
                axis=alt.Axis(labelExpr="split(datum.label, '|')", labelLimit=220, labelOverlap=False))
    links = alt.Chart(table).mark_rule(color=GRAY, strokeWidth=2).encode(y=row, x="honest:Q", x2="with_mistake:Q")
    dots = alt.Chart(table.rename(columns=names).melt("row", list(names.values()), "line", "growth")).encode(
        y=row, x=alt.X("growth:Q", title="Growth a year", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.5])))
    circles = dots.mark_circle(size=130, opacity=1).encode(color=colours(list(names.values()), [BLUE, ORANGE]))
    numbers = [dots.transform_filter(alt.datum.line == line).mark_text(align=side, dx=gap, color=GRAY).encode(
        text=alt.Text("growth:Q", format=".1%")) for line, side, gap in [("Honest test", "right", -12),
                                                                         ("With the mistake", "left", 12)]]
    return alt.layer(links, circles, *numbers).properties(height=alt.Step(42))


st.set_page_config("Backtesting strategies for the stock market", ":material/candlestick_chart:")
st.title("Backtesting strategies for the stock market")
st.write(f"""
This project tests seven ways of picking stocks from the NIFTY 50, the index of 50 large Indian companies.
Three follow a simple rule and four use machine learning. The test runs from {info["first_month"]} to
{info["last_month"]}, and every choice used only what was known on that day.
""")
passed = (tested.verdict == "Passed both tests").sum()
for column, label, value in zip(st.columns(3), ["Passed both tests", "Holding every stock", "NIFTY 50 fund"],
                                [f"{passed} of {len(tested)}", f"{strategies.growth['Hold everything']:.1%} a year",
                                 f"{strategies.growth['NIFTY 50 fund']:.1%} a year"]):
    column.metric(label, value)

st.header("Results")
best = tested.corrected_chance.idxmin()
st.write(f"""
Each strategy owns {info["stocks_held"]} stocks, changes them once a month, and pays taxes, fees and slippage.
It has to pass two tests, and the pass marks were set before any strategy was run.

1. Out of {info["monkeys"]:,} random portfolios, very few do as well. After allowing for {len(tested)} tries,
   the chance of luck must be under 5%.
2. It beats simply holding every stock. The extra return comes with a 95% range, and the whole range must be above zero.
""")
st.table(results_table())
st.write(f"""
{best} was the hardest to explain by luck. It made {tested.extra[best]:.1%} a year more than holding every stock,
with a range from {tested.extra_low[best]:.1%} to {tested.extra_high[best]:.1%}.
""")
with st.expander("What the words mean"):
    st.markdown("""
- Growth a year: the steady yearly rate that turns the starting money into the final money.
- Worst fall: the largest drop from a high point to a later low point, measured at month ends.
- Extra return: the average monthly gap to holding every stock, times 12. It can be larger than the gap between the
  growth numbers, because a strategy that swings more loses more to its falls. After a 50% fall you need a 100% rise.
- Slippage: the real price is often a little worse than the closing price. The test charges 0.1% per trade for it.
- Hold everything: own all the index stocks in equal amounts and rebalance once a month.
- NIFTY 50 fund: NIFTYBEES, a fund anyone can buy that copies the index.
- Momentum: buy the stocks that rose most over the past year, leaving out the last month.
- Low volatility: buy the stocks whose price jumps around the least.
- Buy the dip: buy the stocks that fell most over the last month.
- Machine learning strategies: buy the stocks the model thinks are most likely to beat the middle stock next month.
""")

st.header("One strategy against random monkeys")
st.write("""
A monkey picks its stocks at random. It swaps as many stocks each month as the strategy does and pays the
same rates, so only the choice of stocks is different.
""")
name = st.selectbox("Strategy", tested.index, index=tested.index.get_loc(best))
st.altair_chart(growth_chart(name))
as_good = round(tested.chance_of_luck[name] * (info["monkeys"] + 1)) - 1  # the formula in luck.py, backwards
st.write(f"""
The middle monkey ends below "Hold everything" because swapping stocks costs money. So a strategy can beat the monkeys
and still not clearly beat holding every stock.

The next chart shows the score of every monkey. The Sharpe ratio is the return above a safe bank deposit, divided
by how much the value jumps around. {as_good:,} of the {info["monkeys"]:,} monkeys did as well as {name} or better.
""")
st.altair_chart(monkey_chart(name))

st.header("How well the models learned")
grades = read("model_grades")
st.write(f"""
Every January each model learned from all the earlier months, then scored the stocks for the new year. The question
was always the same: will this stock beat the middle stock next month? Guessing is right 50% of the time (dashed line).
On average the models were right {grades.groupby("model").accuracy.mean().min():.1%} to
{grades.groupby("model").accuracy.mean().max():.1%} of the time.
""")
models = grades.model.unique()
for i in range(0, len(models), 2):
    for column, model in zip(st.columns(2), models[i:i + 2]):
        column.altair_chart(accuracy_chart(model).properties(height=200))
st.write("""
To see which signals the models use, one signal at a time is scrambled and the models are scored again. AUC is a
score for ranking, where 50 is a coin toss and 100 is perfect. A bar on the left means the models did better
without that signal, so what they learned from it was noise.
""")
st.altair_chart(signal_chart())

st.header("Three mistakes that fake a profit")
mistakes = read("mistakes")
costs = mistakes.iloc[-1]
st.write("Here are some of the same tests again, each with one common mistake put in on purpose.")
st.altair_chart(mistakes_chart(mistakes))
st.write(f"""
A company gets into the index by growing large. A test that uses today's list for every past year has already picked
the winners. This is called survivorship bias, and it makes even "Hold everything" look clever.

A model that is tested on the months it learned from has already seen the answers, so its score says nothing about
new months.

{costs.strategy} swaps about {tested.swapped_per_month[costs.strategy]:.0f} of its {info["stocks_held"]} stocks every
month. Taxes, fees and slippage cost it {(costs.with_mistake - costs.honest) * 100:.1f} percentage points a year.
""")

st.header("How far to trust this")
nse = read("nse_check").set_index("year")
gap = nse.our_return_pct - nse.nse_return_pct
sizes = read("other_sizes")
edge = ((tested.extra_high - tested.extra_low) / 2).median()
st.markdown(f"""
- Yahoo has no prices for {len(info["missing_companies"])} companies that were in the index:
  {", ".join(info["missing_companies"])}. That is {info["missing_share"]:.0%} of the data, and most of it is in the
  first four years.
- This probably makes the growth numbers a little too high. NSE publishes the yearly returns of its own equal-weight
  NIFTY 50 index. Holding every stock made {gap.loc[:2014].mean():.1f} percentage points a year more here than in that index
  from {gap.index[0]} to 2014, and {gap.loc[2015:].mean():.1f} more from 2015 to {gap.index[-1]}. The strategies, the monkeys
  and "Hold everything" all choose from the same stocks, so most of this cancels out in the two tests.
- {info["months"]} months is a short time. An edge smaller than about {edge * 100:.0f} percentage points a year cannot
  be told apart from luck here, so "could be luck" does not prove there is no skill.
- The number of stocks was fixed at {info["stocks_held"]} in advance. Trying {", ".join(map(str, sizes.stocks_held.unique()))}
  stocks with all {len(tested)} strategies gives {len(sizes)} results, and {(sizes.extra_low > 0).sum()} of them have a
  range that is fully above zero.
- Taxes and fees are the 2026 rates, used for every year. Broker commission and tax on profits are left out.
- Every trade happens at the closing price plus slippage. A very large investor would pay more.
""")
with st.expander("The numbers behind the page"):
    st.dataframe(read(st.selectbox("Table", sorted(path.stem for path in RESULTS.glob("*.csv")))), hide_index=True)
st.caption("This is a study project. It is not advice to buy or sell anything.")
