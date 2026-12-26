import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

import models


def made_up_rows(pattern):
    """Eight years of random signals. With pattern=1 the first signal helps to predict the answer, with 0 nothing does."""
    rng = np.random.default_rng(4)
    decided = pd.bdate_range("2009-12-31", "2017-11-30", freq="BME")
    index = pd.MultiIndex.from_product([decided, [f"S{i}" for i in range(50)]], names=["decided_on", "ticker"])
    rows = pd.DataFrame(rng.uniform(-1, 1, (len(index), 8)), index, models.COLUMNS)
    day = index.get_level_values(0)
    rows["year"], rows["known_on"] = (day + pd.Timedelta(days=5)).year, day + pd.Timedelta(days=33)
    rows["beat_middle"] = pattern * rows.momentum_12m + rng.normal(0, 1, len(rows)) > 0
    return rows


def test_model_finds_a_planted_pattern(monkeypatch):
    monkeypatch.setattr(models, "FIRST_TEST_YEAR", 2015)
    for pattern, lowest, highest in [(1, 0.60, 1.0), (0, 0.45, 0.55)]:
        rows = made_up_rows(pattern)
        found = models.walk_forward(rows, [LogisticRegression(alpha=10), LogisticRegression(alpha=1)])[0]
        assert lowest < models.roc_auc_score(rows.beat_middle[found.index], found.score) < highest


def test_practice_exam_rejects_a_model_that_only_memorises():
    """The tree learns every past row by heart. It would win if the exam questions were also in the study part."""
    memoriser, simple = DecisionTreeClassifier(random_state=0), LogisticRegression(alpha=10)
    assert models.best_version([memoriser, simple], made_up_rows(pattern=1)) is simple
