# Rate of Change Ratio (ROCR)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils._core import Bound, Flag, _positive_inputs, nan_on_short_input, pure


@nan_on_short_input
@_positive_inputs("close")
@pure
def rocr(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 10,
    talib: Annotated[bool, Flag()] = False,
    **kwargs: Any,
) -> Series:
    """Indicator: Rate of Change Ratio (ROCR)"""
    # Validate Arguments

    # Calculate Result
    if Imports["talib"] and talib:
        from talib import ROCR as TAROCR

        rocr_ = TAROCR(close, length)
    else:
        rocr_ = close / close.shift(length)

    rocr_.name = f"ROCR_{length}"

    return rocr_


rocr.__doc__ = """Rate of Change Ratio (ROCR)

Rate of Change Ratio measures the ratio of the current price to the price
n periods ago.

ROCR = close / close[n]

Sources:
    https://www.investopedia.com/terms/r/rateofchange.asp

Args:
    close (pd.Series): Close price series.
    length (int): The period. Default: 10
    talib (bool): Use TA-Lib if installed. Default: False
    offset (int): Result offset. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: ROCR values.
"""
