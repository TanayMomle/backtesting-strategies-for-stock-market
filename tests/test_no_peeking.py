"""Changing the future must never change a decision made in the past."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import models
from members import DATA, member_table
from prices import load
from signals import SIGNALS, build_rows

SIGNAL_NAMES = list(SIGNALS)


def test_signals_ignore_later_prices(fake_market):
    prices, volumes, members = fake_market
    cut = prices.index[700]
    changed_prices, changed_volumes = prices.copy(), volumes.copy()
    noise = np.random.default_rng(2).uniform(0.2, 5, changed_prices.loc[cut:].shape)
    changed_prices.loc[cut:] *= noise
    changed_volumes.loc[cut:] *= noise

    before, after = (build_rows(p, v, members, "2016-02")
                     for p, v in [(prices, volumes), (changed_prices, changed_volumes)])
    early = before.index.get_level_values("decided_on") < cut
    assert early.sum() > 300
    np.testing.assert_allclose(before[early][SIGNAL_NAMES], after[early][SIGNAL_NAMES], atol=1e-12)
    assert not np.allclose(before[~early][SIGNAL_NAMES], after[~early][SIGNAL_NAMES])  # the change did matter later


def test_models_ignore_later_results(fake_market, monkeypatch):
    prices, volumes, members = fake_market
    monkeypatch.setattr(models, "FIRST_TEST_YEAR", 2018)
    monkeypatch.setattr(models, "best_version", lambda versions, past: versions[0])
    rows = build_rows(prices, volumes, members, "2016-02")
    exam_starts = rows[rows.year == 2018].index.get_level_values("decided_on").min()
    changed = rows.copy()
    unknown = ~(rows.known_on <= exam_starts)
    changed.loc[unknown, "beat_middle"] = ~changed.loc[unknown, "beat_middle"]
    versions = [LogisticRegression()]
    first, second = (models.walk_forward(r, versions)[0]["score"] for r in (rows, changed))
    np.testing.assert_array_equal(first, second)


@pytest.mark.skipif(not (DATA / "prices.csv").exists(), reason="needs the downloaded prices")
def test_real_decisions_stay_the_same_without_the_future():
    """Delete everything after June 2018. All decisions made before that must come out identical."""
    prices, volumes = load()
    tables = []
    for last_day in (None, "2018-06-30"):
        p, v = prices.loc[:last_day], volumes.loc[:last_day]
        tables.append(build_rows(p, v, member_table(p.index, p.columns)))
    everything, short = tables
    assert len(short) > 6000
    np.testing.assert_allclose(short[SIGNAL_NAMES], everything.loc[short.index][SIGNAL_NAMES], atol=1e-9)
