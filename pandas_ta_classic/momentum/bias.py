# Bias (BIAS)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.overlap.ma import ma
from pandas_ta_classic.utils._core import Bound, OneOf, _positive_inputs, nan_on_short_input, pure


@nan_on_short_input
@_positive_inputs("close")
@pure
def bias(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 26,
    mamode: Annotated[str, OneOf(tuple(ma()))] = 'sma',
    **kwargs: Any,
) -> Series:
    """Indicator: Bias (BIAS)"""
    # Validate Arguments

    # Calculate Result
    bma = ma(mamode, close, length=length, **kwargs)
    bias = (close / bma) - 1

    bias.name = f"BIAS_{bma.name}"

    return bias


bias.__doc__ = """Bias (BIAS)

Rate of change between the source and a moving average.

Sources:
    Few internet resources on definitive definition.
    Request by Github user homily, issue #46

Calculation:
    Default Inputs:
        length=26, MA='sma'

    BIAS = (close - MA(close, length)) / MA(close, length)
         = (close / MA(close, length)) - 1

Args:
    close (pd.Series): Series of 'close's
    length (int): The period. Default: 26
    mamode (str): See ```help(ta.ma)```. Default: 'sma'
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    drift (int): Passed to the moving average; only mamode='vidya' reads it.
        Default: 1
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
