# Psychological Line (PSL)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import (
    get_drift,
)
from pandas_ta_classic.utils._core import Bound, nan_on_short_input, pure, skip_leading_nan


@nan_on_short_input
@skip_leading_nan("close")
@pure
def psl(
    close: Series,
    open_: Series | None = None,
    length: Annotated[int, Bound(gt=0)] = 12,
    scalar: Annotated[float, Bound(gt=0)] = 100,
    drift: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Psychological Line (PSL)"""
    # Validate Arguments
    drift = get_drift(drift)

    # Calculate Result
    if open_ is not None:
        diff = np.sign(close - open_)
    else:
        diff = np.sign(close.diff(drift))

    # A bar without a direction (the first diff, a missing close) stays NaN, so
    # every window holding it is NaN: it used to count as a down bar.
    diff[diff <= 0] = 0  # Zero negative values

    psl = scalar * diff.rolling(length).sum()
    psl /= length

    _props = f"_{length}"
    psl.name = f"PSL{_props}"

    return psl


psl.__doc__ = """Psychological Line (PSL)

The Psychological Line is an oscillator-type indicator that compares the
number of the rising periods to the total number of periods. In other
words, it is the percentage of bars that close above the previous
bar over a given period.

Sources:
    https://www.quantshare.com/item-851-psychological-line

Calculation:
    Default Inputs:
        length=12, scalar=100, drift=1

    IF NOT open:
        DIFF = SIGN(close - close[drift])
    ELSE:
        DIFF = SIGN(close - open)

    DIFF[DIFF <= 0] = 0  # NaN stays NaN: a bar without a direction

    PSL = scalar * SUM(DIFF, length) / length  # NaN for a window holding one

Args:
    close (pd.Series): Series of 'close's
    open_ (pd.Series, optional): Series of 'open's
    length (int): It's period. Default: 12
    scalar (float): How much to magnify. Default: 100
    drift (int): The difference period. Default: 1
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
