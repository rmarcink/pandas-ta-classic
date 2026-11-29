# Internal Bar Strength (IBS)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils._core import Flag, nan_on_short_input, pure


@nan_on_short_input
@pure
def ibs(
    high: Series,
    low: Series,
    close: Series,
    talib: Annotated[bool, Flag()] = False,
    **kwargs: Any,
) -> Series:
    """Indicator: Internal Bar Strength (IBS)"""
    # Validate Arguments

    # Calculate Result
    if Imports["talib"] and talib:
        from talib import IBS

        ibs = IBS(high, low, close)
    else:
        bar_range = high - low
        # A bar with no range has no position in it: TA-Lib's IBS reads the middle, 0.5.
        ibs = ((close - low) / bar_range.where(bar_range != 0)).mask(bar_range == 0, 0.5)

    ibs.name = "IBS"

    return ibs


ibs.__doc__ = """Internal Bar Strength (IBS)

Where the close sits within the bar's range: 0 at the low, 1 at the high.
A bar with no range reads 0.5, as TA-Lib's IBS does.

Sources:
    https://ta-lib.org/functions/  (IBS)

Calculation:
    IBS = (close - low) / (high - low)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
