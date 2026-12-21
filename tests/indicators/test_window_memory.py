"""Rolling windows are reduced in blocks of rows, not as one (n - length + 1) x length matrix.

``sliding_window_view`` itself costs nothing, but a reduction over it (``.var(axis=1)``,
``windows - mean``) allocates a temporary of every window at once: a million bars at
length 2000 took 15 GiB. Each indicator below must stay within a fixed budget, whatever
the length.
"""

import tracemalloc

import numpy as np
import pandas as pd
import pytest

import pandas_ta_classic as ta

N, LENGTH = 20_000, 2_000
# The full matrix is (N - LENGTH + 1) * LENGTH * 8 bytes = 275 MiB per temporary.
BUDGET = 64 * 2**20

_rng = np.random.default_rng(7)
_close = pd.Series(100 + np.cumsum(_rng.standard_normal(N)) * 0.1 + 50)
_high, _low = _close + 1, _close - 1

CASES = {
    "variance": lambda: ta.variance(_close, LENGTH),
    "zscore": lambda: ta.zscore(_close, LENGTH),
    "mad": lambda: ta.mad(_close, LENGTH),
    "median": lambda: ta.median(_close, LENGTH),
    "quantile": lambda: ta.quantile(_close, LENGTH, q=0.3),
    "entropy": lambda: ta.entropy(_close, LENGTH),
    "skew": lambda: ta.skew(_close, LENGTH),
    "kurtosis": lambda: ta.kurtosis(_close, LENGTH),
    "linreg": lambda: ta.linreg(_close, LENGTH),
    "linreg_r": lambda: ta.linreg(_close, LENGTH, r=True),
    "maxindex": lambda: ta.maxindex(_close, LENGTH),
    "aroon": lambda: ta.aroon(_high, _low, LENGTH),
    "percentrank": lambda: ta.percentrank(_close, LENGTH),
}


_short = _close.iloc[:3_000].copy()
_short.iloc[[700, 1_500]] = np.nan  # windows holding a missing bar
_short.iloc[2_000:2_100] = _short.iloc[2_000]  # flat windows
SHORT_CASES = {
    "variance": lambda: ta.variance(_short, 50, ddof=1, min_periods=5),
    "zscore": lambda: ta.zscore(_short, 50),
    "mad": lambda: ta.mad(_short, 50),
    "median": lambda: ta.median(_short, 50),
    "quantile": lambda: ta.quantile(_short, 50, q=0.3),
    "entropy": lambda: ta.entropy(_short, 50),
    "skew": lambda: ta.skew(_short, 50),
    "kurtosis": lambda: ta.kurtosis(_short, 50),
    "linreg": lambda: ta.linreg(_short, 50),
    "linreg_r": lambda: ta.linreg(_short, 50, r=True),
    "minmaxindex": lambda: ta.minmaxindex(_short, 50),
    "aroon": lambda: ta.aroon(_short + 1, _short - 1, 50),
    "percentrank": lambda: ta.percentrank(_short, 50),
}


@pytest.mark.parametrize("block", [1, 150, 1_000])
@pytest.mark.parametrize("name", SHORT_CASES)
def test_the_block_size_changes_no_bit(name, block, monkeypatch):
    # a block of 1 value holds one window; 150 and 1,000 values hold 2-3 and 19-20 windows of 50-51,
    # so the last block is shorter than the others
    whole = _frame(SHORT_CASES[name]())
    monkeypatch.setattr("pandas_ta_classic.utils._core._WINDOW_BLOCK", block)
    blocked = _frame(SHORT_CASES[name]())
    pd.testing.assert_frame_equal(blocked, whole, check_exact=True)
    assert blocked.to_numpy().tobytes() == whole.to_numpy().tobytes()


def _frame(result):
    return result.to_frame() if isinstance(result, pd.Series) else result


@pytest.mark.parametrize("name", CASES)
def test_a_long_window_stays_within_a_fixed_memory_budget(name):
    CASES[name]()  # load the module and warm any cache outside the measurement
    tracemalloc.start()
    try:
        CASES[name]()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < BUDGET, f"{name} peaked at {peak / 2**20:.0f} MiB"
