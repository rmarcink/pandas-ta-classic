# Percentage Volume Oscillator (PVO)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic.overlap.ema import ema
from pandas_ta_classic.utils._core import Bound, _windows_in_order, nan_on_short_input, pure


@nan_on_short_input
@pure
def pvo(
    volume: Series,
    fast: Annotated[int, Bound(gt=0)] = 12,
    slow: Annotated[int, Bound(gt=0)] = 26,
    signal: Annotated[int, Bound(gt=0)] = 9,
    scalar: Annotated[float, Bound()] = 100,
    **kwargs: Any,
) -> DataFrame:
    """Indicator: Percentage Volume Oscillator (PVO)"""
    # Validate Arguments
    _windows_in_order("pvo", fast=fast, slow=slow)

    # Calculate Result
    fastma = ema(volume, length=fast)
    slowma = ema(volume, length=slow)
    pvo = scalar * (fastma - slowma)
    pvo /= slowma

    signalma = ema(pvo, length=signal)
    histogram = pvo - signalma

    _props = f"_{fast}_{slow}_{signal}"
    pvo.name = f"PVO{_props}"
    histogram.name = f"PVOh{_props}"
    signalma.name = f"PVOs{_props}"

    data = {pvo.name: pvo, histogram.name: histogram, signalma.name: signalma}
    df = DataFrame(data)
    df.name = pvo.name

    return df


pvo.__doc__ = """Percentage Volume Oscillator (PVO)

Percentage Volume Oscillator is a Momentum Oscillator for Volume.

Sources:
    https://www.fmlabs.com/reference/default.htm?url=PVO.htm

Calculation:
    Default Inputs:
        fast=12, slow=26, signal=9
    EMA = Exponential Moving Average

    PVO = (EMA(volume, fast) - EMA(volume, slow)) / EMA(volume, slow)
    Signal = EMA(PVO, signal)
    Histogram = PVO - Signal

Args:
    volume (pd.Series): Series of 'volume's
    fast (int): The short period. At most slow. Default: 12
    slow (int): The long period. Default: 26
    signal (int): The signal period. Default: 9
    scalar (float): How much to magnify. Default: 100
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: pvo, histogram, signal columns.
"""
