# KDJ (KDJ)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic.overlap.rma import rma
from pandas_ta_classic.utils._core import Bound, nan_on_short_input, pure


@nan_on_short_input
@pure
def kdj(
    high: Series,
    low: Series,
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 9,
    signal: Annotated[int, Bound(gt=0)] = 3,
    **kwargs: Any,
) -> DataFrame:
    """Indicator: KDJ (KDJ)"""
    # Validate Arguments
    _length = max(length, signal)

    # Calculate Result
    highest_high = high.rolling(length).max()
    lowest_low = low.rolling(length).min()

    # A window with no range reads 0.0, TA-Lib's marker for a degenerate
    # window (see willr). The mask sits on the divisor, so a close outside a
    # zero range (malformed OHLC) reads 0.0 too rather than x/0.
    window_range = highest_high - lowest_low
    fastk = (100 * (close - lowest_low) / window_range).mask(window_range == 0, 0.0)

    k = rma(fastk, length=signal)
    d = rma(k, length=signal)
    j = 3 * k - 2 * d

    _params = f"_{length}_{signal}"
    k.name = f"K{_params}"
    d.name = f"D{_params}"
    j.name = f"J{_params}"

    # Prepare DataFrame to return
    kdjdf = DataFrame({k.name: k, d.name: d, j.name: j})
    kdjdf.name = f"KDJ{_params}"

    return kdjdf


kdj.__doc__ = """KDJ (KDJ)

The KDJ indicator is actually a derived form of the Slow
Stochastic with the only difference being an extra line
called the J line. The J line represents the divergence
of the %D value from the %K. The value of J can go
beyond [0, 100] for %K and %D lines on the chart.

Sources:
    https://www.prorealcode.com/prorealtime-indicators/kdj/
    https://docs.anychart.com/Stock_Charts/Technical_Indicators/Mathematical_Description#kdj

Calculation:
    Default Inputs:
        length=9, signal=3
    LL = low for last 9 periods
    HH = high for last 9 periods

    FAST_K = 100 * (close - LL) / (HH - LL)

    K = RMA(FAST_K, signal)
    D = RMA(K, signal)
    J = 3K - 2D

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    length (int): Default: 9
    signal (int): Default: 3
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
