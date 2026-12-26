# Backtesting strategies for the stock market

This project tests seven ways of picking stocks from the NIFTY 50, the index of 50 large Indian companies. Three follow a simple rule and four use machine learning. For each one it asks if the profit came from a good method or from luck.

![The first part of the web page](docs/page.jpg)

## Results

From January 2011 to November 2026, after taxes, fees and slippage (the small loss from trading at a slightly worse price):

| Strategy | Growth a year | Worst fall | Chance of luck | Extra return a year (95% range) | Result |
|---|---|---|---|---|---|
| Momentum | 10.7% | -31% | 92.4% | -6.4% to 4.1% | Could be luck |
| Low volatility | 12.5% | -19% | 30.2% | -5.0% to 5.2% | Could be luck |
| Buy the dip | 14.0% | -40% | 0.3% | -0.6% to 6.8% | Better picks than luck, extra profit not proven |
| Logistic regression | 11.2% | -26% | 28.2% | -6.3% to 4.5% | Could be luck |
| Random forest | 11.3% | -24% | 25.6% | -6.1% to 4.2% | Could be luck |
| Gradient boosting | 8.8% | -33% | 98.0% | -7.9% to 1.3% | Could be luck |
| Neural network | 10.4% | -28% | 81.6% | -6.9% to 3.5% | Could be luck |
| Hold everything | 11.6% | -36% | | | For comparison |
| NIFTY 50 fund | 10.3% | -31% | | | For comparison |

A strategy has to pass two tests, and the pass marks were set before any strategy was run.

1. The chance of luck must be under 5%. It comes from 10,000 random portfolios ("monkeys") that swap as many stocks as the strategy does and pay the same rates, and it allows for the seven tries.
2. The extra return over holding every stock must be above zero across its whole 95% range.

None of the seven passed both. "Buy the dip" passed the first test only. The four models were right 51% to 52% of the time, and guessing is right 50% of the time.

## How it works

| File | What it does |
|---|---|
| `members.py` | Knows which 50 companies were in the index on each day since 2005, including those that were removed later |
| `prices.py` | Downloads daily prices from Yahoo Finance and repairs the known errors in them |
| `signals.py` | Describes every stock at the end of each month with eight signals, using past prices only |
| `models.py` | Trains the four models. Each January they learn from all earlier months, then score the stocks for the new year |
| `engine.py` | Buys the 10 best stocks in equal amounts, holds them for a month and takes off the costs |
| `luck.py` | Runs the monkeys and the two tests |
| `run.py` | Runs everything in order and saves the numbers in `results/` |
| `app.py` | Shows the saved numbers as a web page |

## Run it

It was built and tested with Python 3.14 on Windows. On Mac or Linux, write `.venv/bin/` in place of `.venv\Scripts\`.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

The page opens right away because the results are saved in this repository. These commands run the study again and check the code:

```
.venv\Scripts\python run.py
.venv\Scripts\python -m pytest
```

The first run downloads the prices. After that, a full run takes 1.5 to 3.5 minutes on a laptop. All of it runs on the normal processor, so it needs no graphics card and no cloud account.

## Keep it up to date

`python run.py --refresh` downloads new prices and adds the months that have passed since the last run.

NSE changes the index list every March and September, and sometimes in between. For each change, open `data/members.csv`, fill in the `left` date of the company that was removed, and add a row for the new one. The tests check that there are always 50 companies.

A company that splits in two can look like a crash in the Yahoo prices. One of the tests lists every one-day fall of more than 25%. If it names a stock you have not seen before, read the news for that day. A split goes into `data/price_fixes.csv`.

## Limits

- Yahoo has no prices for seven companies that were in the index during the test, such as HDFC and Ranbaxy. That is 4% of the data, mostly from 2011 to 2014. In those years holding every stock made 2 percentage points a year more here than in NSE's own equal-weight index, so the growth numbers are probably a little too high.
- 191 months is a short time. An edge smaller than about 5 percentage points a year cannot be told apart from luck here.
- The 2026 rates for taxes and fees are used for every year, with 0.1% slippage per trade. Broker commission and tax on profits are left out.
- Every trade happens at the closing price, one trading day after the decision.

## Where the data comes from

- Index members: the [list of changes on Wikipedia](https://en.wikipedia.org/wiki/NIFTY_50), checked against 24 official lists saved by the [Internet Archive](https://web.archive.org/) and against a [second data set](https://github.com/marketcalls/india-index-pit-universe) that starts in 2015.
- Prices: Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance). Yahoo allows personal use only, so the prices are not in this repository.
- Yearly returns of the official equal-weight index, used to check the prices: [NSE and DSP paper, 2021](https://www.dspim.com/documents/nifty50-equal-weight-index_whitepaper_feb-2021.pdf).
- Taxes and fees: [NSE](https://www.nseindia.com/static/invest/first-time-investor-sebi-turnover-fees-stt-other-levies).

This is a study project. It is not advice to buy or sell anything.
