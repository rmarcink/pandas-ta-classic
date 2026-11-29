# Negative Volume Index (NVI)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.momentum.roc import roc
from pandas_ta_classic.utils import (
    signed_series,
)
from pandas_ta_classic.utils._core import Bound, _name_tokens, _positive_inputs, nan_on_short_input, pure, skip_leading_nan


@nan_on_short_input
@_positive_inputs("close")
@skip_leading_nan("close", "volume")
@pure
def nvi(
    close: Series,
    volume: Series,
    length: Annotated[int, Bound(gt=0)] = 1,
    initial: Annotated[int, Bound(gt=0)] = 1000,
    **kwargs: Any,
) -> Series:
    """Indicator: Negative Volume Index (NVI)"""
    # Validate arguments

    # Calculate Result
    roc_ = roc(close=close, length=length)
    signed_volume = signed_series(volume, 1)
    # where(), not signed_volume[signed_volume < 0]: the subset drops the other
    # labels, and realigning it against roc_ rebuilds the index -- which in
    # pandas clears DatetimeIndex.freq on the caller's own index object, so
    # df.ta.nvi() silently unset df.index.freq even with append=False.
    # Each falling-volume bar multiplies the index by 1 + its rate of change, as
    # in TA-Lib's NVI and Fosback's definition; adding the percent change made
    # it another series (#344).
    factor = 1 + signed_volume.where(signed_volume < 0).abs() * roc_ / 100
    factor = factor.fillna(1.0)
    factor.iloc[0] = 1.0
    nvi = initial * factor.cumprod()

    # A bar whose input is missing has no value; the state carries across it.
    nvi = nvi.mask((close.isna() | volume.isna()).to_numpy())

    nvi.name = f"NVI_{length}" + _name_tokens(("initial", initial, 1000))

    return nvi


nvi.__doc__ = """Negative Volume Index (NVI)

The Negative Volume Index is a cumulative indicator that uses volume change in
an attempt to identify where smart money is active.

Sources:
    https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:negative_volume_inde
    https://www.motivewave.com/studies/negative_volume_index.htm

Calculation:
    Default Inputs:
        length=1, initial=1000
    ROC = Rate of Change

    roc = ROC(close, length)
    signed_volume = signed_series(volume, initial=1)
    factor = 1 + signed_volume.where(signed_volume < 0).abs() * roc / 100
    factor = factor.fillna(1); factor.iloc[0] = 1
    nvi = initial * factor.cumprod()

    Multiplicative, as in Fosback's definition and TA-Lib's NVI.

Args:
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    length (int): The short period. Default: 1
    initial (int): The short period. Default: 1000
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
