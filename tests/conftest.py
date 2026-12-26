import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def fake_market():
    """Four years of made-up prices for 30 stocks, moving at random."""
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2015-01-01", "2018-12-31")
    names = [f"S{i:02}" for i in range(30)]
    moves = rng.normal(0.0004, 0.02, (len(days), 30))
    prices = pd.DataFrame(100 * np.exp(moves.cumsum(axis=0)), days, names)
    volumes = pd.DataFrame(rng.integers(1_000, 9_000, prices.shape).astype(float), days, names)
    return prices, volumes, pd.DataFrame(True, days, names)
