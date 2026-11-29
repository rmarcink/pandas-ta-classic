# Simple Moving Average (SMA)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils._core import Bound, Flag, _pos_int, nan_on_short_input, pure


@nan_on_short_input
@pure
def sma(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 10,
    talib: Annotated[bool, Flag()] = False,
    **kwargs: Any,
) -> Series:
    """Indicator: Simple Moving Average (SMA)"""
    # Validate Arguments
    min_periods = _pos_int(kwargs.get("min_periods"), length, "min_periods", gt=None, ge=0, lt=length + 1)

    # Calculate Result
    if Imports["talib"] and talib and min_periods == length:
        from talib import SMA

        sma = SMA(close, length)
    else:
        sma = close.rolling(length, min_periods=min_periods).mean()

    sma.name = f"SMA_{length}"

    return sma


sma.__doc__ = """Simple Moving Average (SMA)

The Simple Moving Average is the classic moving average that is the equally
weighted average over n periods.

Sources:
    https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/simple-moving-average-sma/

Calculation:
    Default Inputs:
        length=10
    SMA = SUM(close, length) / length

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 10
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
