# Price Volume Trend (PVT)
from typing import Any

from pandas import Series

from pandas_ta_classic.momentum.roc import roc
from pandas_ta_classic.utils import (
    get_drift,
)
from pandas_ta_classic.utils._core import _positive_inputs, nan_on_short_input, pure


@nan_on_short_input
@_positive_inputs("close")
@pure
def pvt(
    close: Series,
    volume: Series,
    drift: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Price-Volume Trend (PVT)"""
    # Validate arguments
    drift = get_drift(drift)

    # Calculate Result
    # The fractional change, as in TA-Lib's PVT; a percent made it 100 times larger (#344).
    roc_ = roc(close=close, length=drift, scalar=1)
    pv = roc_ * volume
    pvt = pv.cumsum()

    pvt.name = "PVT"

    return pvt


pvt.__doc__ = """Price-Volume Trend (PVT)

The Price-Volume Trend utilizes the Rate of Change with volume to
and it's cumulative values to determine money flow.

Sources:
    https://www.tradingview.com/wiki/Price_Volume_Trend_(PVT)

Calculation:
    Default Inputs:
        drift=1
    ROC = Rate of Change, as a fraction (scalar=1), as in TA-Lib's PVT
    pv = ROC(close, drift, scalar=1) * volume
    PVT = pv.cumsum()

Args:
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    drift (int): The diff period. Default: 1
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
