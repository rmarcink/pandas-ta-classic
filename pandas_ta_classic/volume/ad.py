# Accumulation/Distribution (AD)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils._core import Flag, nan_on_short_input, pure


@nan_on_short_input
@pure
def ad(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    open_: Series | None = None,
    talib: Annotated[bool, Flag()] = False,
    **kwargs: Any,
) -> Series:
    """Indicator: Accumulation/Distribution (AD)"""
    # Validate Arguments

    # Calculate Result
    if Imports["talib"] and talib and open_ is None:
        from talib import AD

        ad = AD(high, low, close, volume)
    else:
        if open_ is not None:
            ad = close - open_  # AD with Open
        else:
            ad = 2 * close - (high + low)  # AD with High, Low, Close

        # A bar with high == low has no range to normalise by. An epsilon
        # denominator only degrades gracefully while the numerator is zero too,
        # which is the case for the High-Low-Close form but not for the Open
        # one: (close - open_) / eps reaches 1e18, and cumsum() then carries it
        # to the end of the series. The bar reads 0.0, TA-Lib's marker for a
        # degenerate window. See tests/contracts/test_degenerate_input.py.
        high_low_range = high - low
        ad = (ad * (volume / high_low_range.where(high_low_range != 0))).mask(high_low_range == 0, 0.0)
        ad = ad.cumsum()

    ad.name = "AD" if open_ is None else "ADo"

    return ad


ad.__doc__ = """Accumulation/Distribution (AD)

Accumulation/Distribution indicator utilizes the relative position
of the close to it's High-Low range with volume.  Then it is cumulated.

Sources:
    https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/accumulationdistribution-ad/

Calculation:
    CUM = Cumulative Sum
    if 'open':
        AD = close - open
    else:
        AD = 2 * close - high - low

    hl_range = high - low
    AD = AD * volume / hl_range
    AD = CUM(AD)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    open_ (pd.Series): Series of 'open's
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
