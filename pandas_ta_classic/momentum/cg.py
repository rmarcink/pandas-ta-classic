# Center of Gravity (CG)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils._core import Bound, _positive_inputs, _sliding_weighted_ma, nan_on_short_input, pure


@nan_on_short_input
@_positive_inputs("close")
@pure
def cg(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 10,
    **kwargs: Any,
) -> Series:
    """Indicator: Center of Gravity (CG)"""
    # Validate Arguments

    # Calculate Result
    coefficients = np.array([length - i for i in range(length)])
    numerator = -_sliding_weighted_ma(close, length, coefficients)
    cg = numerator / close.rolling(length).sum()

    cg.name = f"CG_{length}"

    return cg


cg.__doc__ = """Center of Gravity (CG)

The Center of Gravity Indicator by John Ehlers attempts to identify turning
points while exhibiting zero lag and smoothing.

Sources:
    http://www.mesasoftware.com/papers/TheCGOscillator.pdf

Calculation:
    Default Inputs:
        length=10

Args:
    close (pd.Series): Series of 'close's
    length (int): The length of the period. Default: 10
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
