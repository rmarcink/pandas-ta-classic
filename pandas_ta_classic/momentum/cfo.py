# Chande Forecast Oscillator (CFO)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.overlap.linreg import linreg
from pandas_ta_classic.utils._core import Bound, _positive_inputs, nan_on_short_input, pure


@nan_on_short_input
@_positive_inputs("close")
@pure
def cfo(
    close: Series,
    length: Annotated[int, Bound(gt=1)] = 9,
    scalar: Annotated[float, Bound()] = 100,
    **kwargs: Any,
) -> Series:
    """Indicator: Chande Forecast Oscillator (CFO)"""
    # Validate Arguments

    # Finding linear regression of Series
    _linreg = linreg(close, length=length, tsf=True)
    cfo = scalar * (close - _linreg)
    cfo /= close

    cfo.name = f"CFO_{length}"

    return cfo


cfo.__doc__ = """Chande Forecast Oscillator (CFO)

The Forecast Oscillator calculates the percentage difference between the actual
price and the Time Series Forecast (the endpoint of a linear regression line).

Sources:
    https://www.fmlabs.com/reference/default.htm?url=ForecastOscillator.htm

Calculation:
    Default Inputs:
        length=9, scalar=100
    LINREG = Linear Regression

    CFO = scalar * (close - LINERREG(length, tdf=True)) / close

Args:
    close (pd.Series): Series of 'close's
    length (int): The period. Default: 9
    scalar (float): How much to magnify. Default: 100
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
