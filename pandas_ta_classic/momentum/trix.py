# TRIX (TRIX)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic.overlap.ema import ema
from pandas_ta_classic.utils import (
    get_drift,
)
from pandas_ta_classic.utils._core import Bound, Flag, _positive_inputs, nan_on_short_input, pure


@nan_on_short_input
@_positive_inputs("close")
@pure
def trix(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 30,
    signal: Annotated[int, Bound(gt=0)] = 9,
    scalar: Annotated[float, Bound()] = 100,
    talib: Annotated[bool, Flag()] = False,
    drift: int | None = None,
    **kwargs: Any,
) -> DataFrame:
    """Indicator: Trix (TRIX)"""
    # Validate Arguments
    drift = get_drift(drift)

    # Calculate Result — propagate talib to EMA so all three stages use same backend
    ema1 = ema(close=close, length=length, talib=talib, **kwargs)
    ema2 = ema(close=ema1, length=length, talib=talib, **kwargs)
    ema3 = ema(close=ema2, length=length, talib=talib, **kwargs)
    trix = scalar * (ema3 / ema3.shift(drift) - 1)

    trix_signal = trix.rolling(signal).mean()

    trix.name = f"TRIX_{length}_{signal}"
    trix_signal.name = f"TRIXs_{length}_{signal}"

    # Prepare DataFrame to return
    df = DataFrame({trix.name: trix, trix_signal.name: trix_signal})
    df.name = f"TRIX_{length}_{signal}"

    return df


trix.__doc__ = """Trix (TRIX)

TRIX is a momentum oscillator to identify divergences.

Sources:
    https://www.tradingview.com/wiki/TRIX

Calculation:
    Default Inputs:
        length=18, drift=1
    EMA = Exponential Moving Average
    ROC = Rate of Change
    ema1 = EMA(close, length)
    ema2 = EMA(ema1, length)
    ema3 = EMA(ema2, length)
    TRIX = 100 * ROC(ema3, drift)

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 30
    signal (int): It's period. Default: 9
    scalar (float): How much to magnify. Default: 100
    drift (int): The difference period. Default: 1
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    adjust (bool, optional): Forwarded to each ema(). Default: False
    sma (bool, optional): Forwarded to each ema(): seed it with an SMA.
        Default: True
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
