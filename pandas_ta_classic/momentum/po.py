# Projection Oscillator (PO)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.overlap.linreg import linreg
from pandas_ta_classic.utils._core import Bound, _positive_inputs, nan_on_short_input, pure


@nan_on_short_input
@_positive_inputs("close")
@pure
def po(
    close: Series,
    length: Annotated[int, Bound(gt=1)] = 14,
    **kwargs: Any,
) -> Series:
    """Indicator: Projection Oscillator (PO)"""
    # Validate arguments

    # Calculate Result
    # Linear regression
    lr = linreg(close, length=length)

    # Projection oscillator as percentage (protect against lr=0)
    po = 100 * (close - lr) / lr.replace(0, float("nan"))

    po.name = f"PO_{length}"

    return po


po.__doc__ = """Projection Oscillator (PO)

The Projection Oscillator measures the percentage deviation of price from its
linear regression trend line. It helps identify overbought and oversold conditions
relative to the trend.

Sources:
    https://www.tradingview.com/script/CDdh2vTz-Projection-Oscillator/
    Technical Analysis of Stock Trends by Edwards & Magee

Calculation:
    Default Inputs:
        length=14

    LR = Linear Regression(close, length)
    PO = 100 * (close - LR) / LR

Args:
    close (pd.Series): Series of 'close's
    length (int): The period. Default: 14
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
