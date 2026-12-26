"""Trains four kinds of model on past months only, then lets each one score the year that follows."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

from signals import SIGNALS

FIRST_TEST_YEAR = 2011
COLUMNS = list(SIGNALS)

# Each model comes in a few versions, from cautious to flexible.
MODELS = {
    "Logistic regression": [LogisticRegression(alpha=alpha) for alpha in (1000, 100, 10, 1)],
    "Random forest": [RandomForestClassifier(300, max_depth=depth, min_samples_leaf=50, n_jobs=-1, random_state=0)
                      for depth in (2, 4, 8)],
    "Gradient boosting": [HistGradientBoostingClassifier(learning_rate=0.05, max_depth=depth, min_samples_leaf=50,
                                                         random_state=0) for depth in (1, 2, 4)],
    "Neural network": [MLPClassifier((16,), alpha=alpha, early_stopping=True, max_iter=500, random_state=0)
                       for alpha in (0.1, 1, 10)],
}


def train(model, rows):
    return clone(model).fit(rows[COLUMNS], rows.beat_middle)


def score(model, rows):
    """The model's chance (0 to 1) that each stock will beat the middle stock next month."""
    return model.predict_proba(rows[COLUMNS])[:, 1]


def best_version(versions, past):
    """Hold back the last two years of the past as a practice exam and keep the version that does best."""
    decided = past.index.get_level_values("decided_on")
    start = decided.unique().sort_values()[-24]
    study, practice = past[past.known_on <= start], past[decided >= start]
    return max(versions, key=lambda model: roc_auc_score(practice.beat_middle, score(train(model, study), practice)))


def walk_forward(rows, versions):
    """Every January, learn from all results known by then and score the stocks for that year.

    Returns the scores, plus the scores we would get if one signal at a time were scrambled.
    Those show how much the model relies on each signal.
    """
    rng = np.random.default_rng(0)
    parts, chosen = [], {}
    for year in range(FIRST_TEST_YEAR, rows.year.max() + 1):
        exam = rows[rows.year == year]
        exam_starts = exam.index.get_level_values("decided_on").min()
        past = rows[rows.known_on <= exam_starts]
        version = best_version(versions, past)
        model = train(version, past)
        part = pd.DataFrame({"score": score(model, exam)}, index=exam.index)
        for signal in COLUMNS:
            part[signal] = score(model, exam.assign(**{signal: rng.permutation(exam[signal])}))
        parts.append(part)
        chosen[year] = str(version)
    return pd.concat(parts), chosen
