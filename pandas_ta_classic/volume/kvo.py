# Klinger Volume Oscillator (KVO)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic.overlap.hlc3 import hlc3
from pandas_ta_classic.overlap.ma import _ma_windows, ma
from pandas_ta_classic.utils import (
    signed_series,
)
from pandas_ta_classic.utils._core import Bound, OneOf, _on_valid_rows, _windows_in_order, nan_on_short_input, pure, skip_leading_nan


@nan_on_short_input
@skip_leading_nan("high", "low", "close", "volume")
@pure
def kvo(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    fast: Annotated[int, Bound(gt=0)] = 34,
    slow: Annotated[int, Bound(gt=0)] = 55,
    signal: Annotated[int, Bound(gt=0)] = 13,
    mamode: Annotated[str, OneOf(tuple(ma()))] = 'ema',
    **kwargs: Any,
) -> DataFrame:
    """Indicator: Klinger Volume Oscillator (KVO)"""
    # Validate arguments
    _windows_in_order("kvo", fast=fast, slow=slow)
    _ma_windows(mamode, fast=fast, signal=signal)
    _length = max(fast, slow, signal)

    # Calculate Result
    signed_volume = volume * signed_series(hlc3(high, low, close))
    _kvo_fast = _on_valid_rows(signed_volume, lambda s: ma(mamode, s, length=fast))
    _kvo_slow = _on_valid_rows(signed_volume, lambda s: ma(mamode, s, length=slow))
    kvo = _kvo_fast - _kvo_slow
    kvo_signal = _on_valid_rows(kvo, lambda s: ma(mamode, s, length=signal))

    _props = f"_{fast}_{slow}_{signal}"
    kvo.name = f"KVO{_props}"
    kvo_signal.name = f"KVOs{_props}"

    # Prepare DataFrame to return
    data = {kvo.name: kvo, kvo_signal.name: kvo_signal}
    df = DataFrame(data)
    df.name = f"KVO{_props}"

    return df


kvo.__doc__ = """Klinger Volume Oscillator (KVO)

This indicator was developed by Stephen J. Klinger. It is designed to predict
price reversals in a market by comparing volume to price.

Sources:
    https://www.investopedia.com/terms/k/klingeroscillator.asp
    https://www.daytrading.com/klinger-volume-oscillator

Calculation:
    Default Inputs:
        fast=34, slow=55, signal=13
    EMA = Exponential Moving Average

    SV = volume * signed_series(HLC3)  # NaN on the first bar: no direction yet
    KVO = EMA(SV, fast) - EMA(SV, slow)
    Signal = EMA(KVO, signal)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    fast (int): The fast period. At most slow. Default: 34
    slow (int): The slow period. Default: 55
    signal (int): The signal period. Default: 13
    mamode (str): See ```help(ta.ma)```. Default: 'ema'
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: KVO and Signal columns.
"""
