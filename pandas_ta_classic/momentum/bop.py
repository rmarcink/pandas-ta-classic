# Balance of Power (BOP)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils._core import Bound, Flag, nan_on_short_input, pure


@nan_on_short_input
@pure
def bop(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    scalar: Annotated[float, Bound()] = 1,
    talib: Annotated[bool, Flag()] = False,
    **kwargs: Any,
) -> Series:
    """Indicator: Balance of Power (BOP)"""
    # Validate Arguments

    # Calculate Result
    # TA-Lib cannot express a non-default scalar; run natively instead of ignoring it
    if Imports["talib"] and talib and scalar == 1:
        from talib import BOP

        bop = BOP(open_, high, low, close)
    else:
        high_low_range = high - low
        close_open_range = close - open_
        bop = scalar * close_open_range / high_low_range
        # A fully flat bar (high == low, hence open == close) has no direction:
        # TA-Lib returns 0 there, where the division gives 0/0.
        bop = bop.where(high != low, 0.0)

    bop.name = "BOP"

    return bop


bop.__doc__ = """Balance of Power (BOP)

Balance of Power measure the market strength of buyers against sellers.

Sources:
    http://www.worden.com/TeleChartHelp/Content/Indicators/Balance_of_Power.htm

Calculation:
    BOP = scalar * (close - open) / (high - low)

Args:
    open_ (pd.Series): Series of 'open's
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    scalar (float): How much to magnify. Default: 1
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
