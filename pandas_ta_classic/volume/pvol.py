# Price Volume (PVOL)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.utils import (
    signed_series,
)
from pandas_ta_classic.utils._core import Flag, Options, _positive_inputs, nan_on_short_input, pure


@nan_on_short_input
@_positive_inputs("close")
@pure
def pvol(
    close: Series,
    volume: Series,
    **kwargs: Annotated[Any, Options(signed=Flag(False))],
) -> Series:
    """Indicator: Price-Volume (PVOL)"""
    # Validate arguments
    signed = kwargs.pop("signed")

    # Calculate Result
    pvol = close * volume
    if signed:
        pvol *= signed_series(close)

    pvol.name = "PVOL"

    return pvol


pvol.__doc__ = """Price-Volume (PVOL)

Returns a series of the product of price and volume.

Calculation:
    if signed:
        pvol = signed_series(close) * close * volume
    else:
        pvol = close * volume

Args:
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    signed (bool): Keeps the sign of the difference in 'close's. The first
        bar has no difference and reads NaN. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
