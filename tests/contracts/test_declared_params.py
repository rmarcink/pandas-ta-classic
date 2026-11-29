"""Declared parameters (``length: Annotated[int, Bound(gt=1)] = 10``, issue #397).

Five contracts:

* a declared bound is the one the indicator enforces: the value just inside it
  is accepted and the value just outside it rejected, so a body check stricter
  than the declaration fails (``ssf`` declared ``poles`` as ``gt=0`` while its
  body accepted only 2 and 3, and ``ta.defaults()`` reported the wrong range).
  The edges come from the declaration, so a bound changed in the declaration
  itself is not caught here;
* the smallest values have a meaning that does not come from the declaration:
  a window of one bar has its closed form (an average of one bar is the bar),
  and a factor a column is affine in (a band's width, a scaled output) stays
  affine at 1 and 0.5, so a bound tightened to ``gt=1`` fails;
* every sweep that finds parameters by scraping the body for validation calls
  also finds the declared ones (moving ``_pos_int(length, 10, ...)`` into the
  signature silently dropped 221 parametrized tests until the scrapers read the
  markers too);
* a window handed to ``ma(mamode, ...)`` is checked against the chosen MA's own
  declared bound, so the error names the caller's parameter
  (``stoch(d=1, mamode="hma")`` raised ``stoch() length must be ...``);
* ``ta.defaults()`` reports what the markers declare.
"""

import inspect
import math
import os
import subprocess
import sys
import typing
import warnings
from typing import Annotated, Any

import numpy as np
import pandas as pd
import pytest

import pandas_ta_classic as ta
from pandas_ta_classic.overlap.ma import _MA_DISPATCH
from pandas_ta_classic.utils._core import Bound, OneOf, declared_params, nan_on_short_input
from tests.contracts import INDICATORS, code_defaults, declared, inputs, plain_annotation, spy, string_choices

DECLARING = [name for name in INDICATORS if declared(name)]


def _edges(bound: Bound, integer: bool) -> tuple[list[float], list[float]]:
    """The values just inside *bound* and just outside it.

    A whole number takes the first integer on each side. A real number is
    rejected exactly at ``gt`` and ``lt`` and one ulp below ``ge``; inside, it
    takes ``ge`` itself, or the middle of the first unit step past ``gt`` or
    before ``lt``, so a bound moved by one is caught on either side.
    """
    inside, outside = [], []
    low = bound.gt if bound.gt is not None else bound.ge
    if low is not None:
        if integer:
            first = math.floor(low) + 1 if bound.gt is not None else math.ceil(low)
            inside.append(first)
            outside.append(first - 1)
        else:
            top = min(bound.lt, low + 1) if bound.lt is not None else low + 1
            inside.append(low if bound.gt is None else (low + top) / 2)
            outside.append(low if bound.gt is not None else math.nextafter(low, -math.inf))
    if bound.lt is not None:
        if integer:
            inside.append(math.ceil(bound.lt) - 1)
        else:
            bottom = max(low, bound.lt - 1) if low is not None else bound.lt - 1
            inside.append((bottom + bound.lt) / 2)
        outside.append(bound.lt)
    return inside, outside


_EDGE_FRAME = spy(400)
_EDGE_CASES = [
    (name, param, value, accepted)
    for name in DECLARING
    for param, spec in declared(name).items()
    if isinstance(spec.marker, Bound)
    for values, accepted in zip(_edges(spec.marker, spec.integer), (True, False))
    for value in values
]


def test_the_edge_sweep_found_the_bounds():
    rows = {(name, param, value, accepted) for name, param, value, accepted in _EDGE_CASES}
    assert {("sma", "length", 1, True), ("sma", "length", 0, False), ("hma", "length", 2, True), ("hma", "length", 1, False)} <= rows
    assert {("lrsi", "gamma", 0.5, True), ("lrsi", "gamma", 1, False), ("macdext", "fastmatype", 8, True), ("macdext", "fastmatype", 9, False)} <= rows
    assert ("cpr", "virgin_lookforward", 1, True) in rows  # an option read from **kwargs
    assert len(_EDGE_CASES) > 600


@pytest.mark.parametrize(("name", "param", "value", "accepted"), _EDGE_CASES, ids=lambda v: str(v))
def test_a_declared_bound_is_the_one_enforced(name, param, value, accepted):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            getattr(ta, name)(**inputs(name, _EDGE_FRAME), **{param: value})
        error = ""
    except ValueError as raised:  # any other exception fails the test as it is
        error = str(raised)
    rejected = f"{name}() {param} must be " in error
    if accepted:
        assert not rejected, f"{name}({param}={value!r}) is inside the declared bound but rejected: {error}"
    else:
        assert rejected, f"{name}({param}={value!r}) is outside the declared bound but not rejected: {error}"


# A window of one bar has a closed form: an average of one bar is the bar, its spread is 0, a change
# over one bar is the one-bar change. Each holds by the definition, not by measuring the indicator.
def _one_bar(df: pd.DataFrame) -> dict[str, pd.Series]:
    """{indicator: its first column with ``length=1``}, written from the definition."""
    o, h, l, c, v = (df[k] for k in ("open", "high", "low", "close", "volume"))
    prev = c.shift(1)
    known = prev.notna()
    true_range = (pd.concat([h, prev], axis=1).max(axis=1) - pd.concat([l, prev], axis=1).min(axis=1)).where(known)
    up, down = h - h.shift(1), l.shift(1) - l
    same = ("sma", "ema", "rma", "wma", "dema", "tema", "trima", "t3", "zlma", "fwma", "pwma", "sinwma", "swma", "alma", "vidya", "vwma")
    forms = {name: c for name in (*same, "midpoint", "rolling_max", "rolling_min", "rolling_sum", "median", "quantile", "minmax")}
    forms.update({name: c * 0 for name in ("mad", "md", "entropy", "bias", "ui")})
    forms.update(
        {
            "mom": c - prev,
            "slope": c - prev,
            "roc": 100 * (c - prev) / prev,
            "rocp": (c - prev) / prev,
            "percent_return": c / prev - 1,
            "log_return": np.log(c / prev),
            "rocr": c / prev,
            "rocr100": 100 * c / prev,
            "increasing": (c > prev).astype(float).where(known),
            "decreasing": (c < prev).astype(float).where(known),
            "rsi": (100.0 * (c > prev)).where(known),  # all of one bar's move is up or down
            "psl": 100.0 * (c > o),  # the share of up bars (close above open) in a window of one
            "cmo": 100 * np.sign(c - prev),
            "efi": (c - prev) * v,
            "pgo": (c * 0).where(known),  # close less its one-bar average, over a one-bar ATR
            "midprice": (h + l) / 2,
            "willr": 100 * (c - h) / (h - l),
            "qstick": c - o,
            "atr": true_range,
            "natr": 100 * true_range / c,
            "plus_dm": up.where((up > down) & (up > 0), 0.0),
            "minus_dm": down.where((down > up) & (down > 0), 0.0),
        }
    )
    return forms


_ONE_BAR_FRAME = spy(400)
_ONE_BAR = _one_bar(_ONE_BAR_FRAME)
# Worst relative difference measured: 7.8e-15 (willr, whose window range is high - low).
_ONE_BAR_RTOL = 1e-13

_RECURSION = "a recursion seeded from its first bars: the definition names no form for one bar"
# Indicators that accept length=1 without a form above, with the reason. A new one fails
# test_every_one_bar_window_is_decided until it has a form or a reason.
NO_ONE_BAR_FORM = {
    **{name: _RECURSION for name in ("decay", "edecay", "kama", "mcgd", "rsx", "ssf", "nvi", "pvi", "trix", "trixh")},
    "lrsi": "length is no window: it only names the column",
    **{
        name: "OPEN: a one-bar form is not written down yet"
        for name in (
            "aberration", "accbands", "adr", "adx", "adxr", "aroon", "avolume", "brar", "cci", "cdl_doji", "ce", "cg",
            "cmf", "coppock", "cvi", "dm", "dpo", "dsp", "dx", "eom", "er", "eri", "fisher", "kc", "kdj", "long_run",
            "maxindex", "mfi", "minindex", "minmaxindex", "mmar", "pmax", "pso", "qqe", "rainbow", "rogerssatchell",
            "rvgi", "rvol", "short_run", "smc_sweep", "stochrsi", "supertrend", "thermo", "ttm_trend", "vfi", "vhf", "vortex",
        )
    },
}


def _accepts_one_bar(name: str) -> bool:
    spec = declared(name).get("length")
    return spec is not None and isinstance(spec.marker, Bound) and spec.integer and (spec.marker.gt == 0 or spec.marker.ge == 1)


def test_every_one_bar_window_is_decided():
    """Every indicator whose declared length takes 1 has a one-bar form here or a reason why not."""
    accepting = {name for name in DECLARING if _accepts_one_bar(name)}
    assert accepting - set(_ONE_BAR) - set(NO_ONE_BAR_FORM) == set(), "add a form to _one_bar() or a reason to NO_ONE_BAR_FORM"
    assert set(_ONE_BAR) & set(NO_ONE_BAR_FORM) == set()
    assert set(NO_ONE_BAR_FORM) <= accepting, "a reason for an indicator that no longer takes length=1"


@pytest.mark.parametrize("name", sorted(_ONE_BAR))
def test_a_window_of_one_bar_has_its_closed_form(name):
    """``length=1`` is accepted where it means something, and means it: a bound tightened to
    ``gt=1`` fails here, which a test reading the bound from the declaration cannot see."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = getattr(ta, name)(**inputs(name, _ONE_BAR_FRAME), length=1)
    result = result.iloc[:, 0] if isinstance(result, pd.DataFrame) else result
    pd.testing.assert_series_equal(result, _ONE_BAR[name], check_names=False, check_dtype=False, rtol=_ONE_BAR_RTOL, atol=0)


def _real_factor_cases() -> list[tuple[str, str]]:
    """Declared real parameters without an upper bound (``scalar``, ``multiplier``, ``std``). Not filtered on the
    lower bound: a factor declared ``gt=1`` by mistake stays in the sweep and fails at 0.5."""
    return [
        (name, param)
        for name in DECLARING
        for param, spec in declared(name).items()
        if isinstance(spec.marker, Bound) and not spec.integer and spec.marker.lt is None
    ]


def _with(name: str, param: str, value: float) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = getattr(ta, name)(**inputs(name, _ONE_BAR_FRAME), **{param: value})
    return result.to_frame() if isinstance(result, pd.Series) else result


def _off_line(at: tuple[float, float, float], values: tuple) -> float:
    """How far values[2] is from the line through values[0] and values[1], relative to the largest value."""
    a, b, c = (v.to_numpy(dtype=float, na_value=math.nan) for v in values)
    known = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)  # emv and eom read +-inf where volume is 0
    if not known.any():
        return math.inf
    a, b, c = a[known], b[known], c[known]
    predicted = a + (b - a) * (at[2] - at[0]) / (at[1] - at[0])
    scale = max(abs(a).max(), abs(b).max(), abs(c).max()) or 1.0
    return float(abs(predicted - c).max() / scale)


# Worst deviation from the line measured: 1.7e-15 relative (bbands' bandwidth).
_LINE_RTOL = 2e-14


def _affine_columns(name: str, param: str) -> list[int]:
    """Positions of the columns that move along a line as the parameter goes 2, 3, 4 (a band's mid +- m * width,
    a scaled output). By position: the value is in the column names (BBL_5_2.0). The points are above 1, so a
    bound tightened to ``gt=1`` does not take the parameter out of the sweep."""
    try:
        f2, f3, f4 = (_with(name, param, v) for v in (2.0, 3.0, 4.0))
    except ValueError as error:  # 2, 3 or 4 breaks a rule between parameters (squeeze_pro's wide > normal > narrow)
        if f"{name}() {param} must be " in str(error):
            raise
        return []
    columns = [(k, f2.iloc[:, k], f3.iloc[:, k], f4.iloc[:, k]) for k in range(f2.shape[1])]
    # A signal (0/1, -1/0/1) can lie on a line at three points by chance: it needs more than three values.
    return [
        k
        for k, a, b, c in columns
        if a.nunique() > 3 and a.ne(b).any() and a.isna().equals(c.isna()) and _off_line((2, 3, 4), (a, b, c)) <= _LINE_RTOL
    ]


# Factors that look affine at 1, 2 and 4 but are not, with the reason.
_NOT_AFFINE = {
    ("psar", "af0"): "the starting acceleration of a recursion; above the maximum af of 0.2 the SAR lies on a line by chance",
    ("mcgd", "c"): "the body requires c <= 1, which Bound cannot declare (it has gt, ge and lt only)",
    ("swak_bp", "delta"): "the body requires delta <= 0.5 (TA-Lib's range), which Bound cannot declare",
    ("squeeze_pro", "kc_scalar_wide"): "must stay above kc_scalar_normal (1.5), so 1 and 0.5 are rejected by that rule",
}
_AFFINE = [(name, param, cols) for name, param in _real_factor_cases() if (name, param) not in _NOT_AFFINE and (cols := _affine_columns(name, param))]


def test_the_affine_sweep_found_the_scaled_outputs():
    found = {(name, param) for name, param, _ in _AFFINE}
    assert {("bbands", "std"), ("kc", "scalar"), ("psl", "scalar"), ("roc", "scalar"), ("ce", "multiplier")} <= found
    assert len(found) >= 13


@pytest.mark.parametrize(("name", "param", "columns"), _AFFINE, ids=lambda v: v if isinstance(v, str) else "-".join(map(str, v)))
def test_a_real_factor_below_one_stays_on_its_line(name, param, columns):
    """A column that is affine in a factor between 2 and 4 is affine at 1 and 0.5 too. Both values are
    inside ``gt=0``: a bound tightened to ``gt=1``, or a factor applied in a way that is not linear, fails."""
    f2, f4 = (_with(name, param, v) for v in (2.0, 4.0))
    for value in (1.0, 0.5):
        at = _with(name, param, value)
        for k in columns:
            assert _off_line((2, 4, value), (f2.iloc[:, k], f4.iloc[:, k], at.iloc[:, k])) <= _LINE_RTOL, f"{name}({param}={value}): {at.columns[k]} is off the line"


@pytest.mark.parametrize("name", DECLARING)
def test_the_scrapers_see_every_declared_default(name):
    source = inspect.getsource(inspect.getmodule(inspect.unwrap(getattr(ta, name))))
    scraped, choices = code_defaults(source), string_choices(name)
    for param, spec in declared(name).items():
        if spec.default is not None:
            assert scraped.get(param) == spec.default, f"{name}({param}): code_defaults() reads {scraped.get(param)!r}, declared {spec.default!r}"
        if isinstance(spec.marker, OneOf):
            assert choices.get(param) == sorted(spec.marker.choices), f"{name}({param}): string_choices() misses the declared choices"


def test_some_indicators_declare():
    assert len(DECLARING) >= 7


# The MAs whose declared length bound is stricter than > 0, with the smallest value it rejects.
_STRICT_MAS = {
    mamode: int(spec.marker.gt)
    for mamode, fn in _MA_DISPATCH.items()
    if (spec := declared_params(fn).get("length")) is not None and isinstance(spec.marker, Bound) and (spec.marker.gt or 0) >= 1
}
_EXCLUDED = {"offset", "drift"}


def _mamode_cases():
    rows = []
    for name in INDICATORS:
        sig = inspect.signature(getattr(ta, name))
        if "mamode" not in sig.parameters or string_choices(name).get("mamode", ()) not in (None, sorted(_MA_DISPATCH)):
            continue  # mavp takes TA-Lib's integer enum
        for param, spec in sig.parameters.items():
            annotation = plain_annotation(spec.annotation)
            if param not in _EXCLUDED and (annotation is int or int in typing.get_args(annotation)):
                rows += [(name, param, mamode) for mamode in sorted(_STRICT_MAS)]
    return rows


def _error(name: str, kwargs: dict) -> str | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            getattr(ta, name)(**inputs(name, spy()), **kwargs)
    except ValueError as error:
        return str(error)
    return None


@pytest.mark.parametrize(("name", "param", "mamode"), _mamode_cases())
def test_a_window_too_small_for_the_chosen_ma_names_the_parameter_passed(name, param, mamode):
    value = _STRICT_MAS[mamode]
    error = _error(name, {param: value, "mamode": mamode})
    default_error = _error(name, {param: value})
    if default_error is not None:  # rejected whatever the MA (apo(slow=1): fast must be <= slow)
        assert error == default_error
    elif error is not None:
        assert error.startswith(f"{name}() {param} "), error


def test_the_mamode_sweep_found_the_strict_mas():
    assert set(_STRICT_MAS) >= {"hma", "linreg"}
    assert len(_mamode_cases()) > 40


def test_defaults_reports_the_declaration():
    assert ta.defaults("hma") == {"length": {"kind": "int", "default": 10, "gt": 1, "ge": None, "lt": None, "in_kwargs": False}}
    adx = ta.defaults("adx")
    assert adx["lensig"]["default_from"] == "length" and adx["lensig"]["default"] is None
    assert adx["mamode"]["default"] == "rma" and "hma" in adx["mamode"]["choices"]
    assert ta.defaults("squeeze")["lazybear"] == {"kind": "bool", "default": False, "in_kwargs": True}
    assert ta.defaults(ta.sma) == ta.defaults("sma")


@pytest.mark.parametrize(
    ("indicator", "message"),
    [
        (None, r"defaults\(\) requires 'indicator', got None"),
        ("nope", r"defaults\(\) indicator must be the name"),
        ("ha", r"declares no parameters"),  # no parameter but offset: stays undeclared after step 2
    ],
)
def test_defaults_rejects_what_it_cannot_describe(indicator, message):
    with pytest.raises(ValueError, match=message):
        ta.defaults(indicator)


def test_a_declared_option_is_validated_and_resolved():
    close = spy()["close"]
    with pytest.raises(ValueError, match=r"linreg\(\) slope must be True or False, got 1"):
        ta.linreg(close, slope=1)
    assert ta.linreg(close, slope=None).equals(ta.linreg(close))
    assert ta.adx(spy()["high"], spy()["low"], close, length=7).columns.tolist() == ["ADX_7", "DMP_7", "DMN_7"]


@pytest.mark.parametrize("name", DECLARING)
def test_an_explicit_none_selects_the_declared_default(name):
    """#305's rule still holds for callers: passing None for every declared parameter
    gives exactly the default call, so df.ta, strategy() and user code keep working."""
    frame = spy()
    nones = {param: None for param in declared(name)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = getattr(ta, name)(**inputs(name, frame))
        explicit = getattr(ta, name)(**inputs(name, frame), **nones)
    if isinstance(default, pd.Series):
        pd.testing.assert_series_equal(explicit, default)
    else:
        pd.testing.assert_frame_equal(explicit, default)


def test_defaults_rejects_a_value_that_is_no_indicator():
    with pytest.raises(TypeError, match=r"defaults\(\) indicator must be the name of an indicator or an indicator function, got 42"):
        ta.defaults(42)


def test_a_declaration_that_cannot_resolve_fails_when_the_indicator_is_defined():
    """A default_from that names an undeclared or later parameter, and a marker hidden in a
    string annotation, would be skipped or fail only at a call: both raise at definition."""
    with pytest.raises(TypeError, match=r"lensig: default_from='length' must name a declared parameter before it"):

        @nan_on_short_input
        def later(
            close, lensig: Annotated[int | None, Bound(gt=0, default_from="length")] = None, length: Annotated[int, Bound(gt=0)] = 3, **kwargs: Any
        ):
            return close

    def stringly(close, length: "Annotated[int, Bound(gt=0)]" = 3):
        return close

    with pytest.raises(TypeError, match=r"declares length as a string annotation"):
        declared_params(stringly)


def test_declared_choices_keep_their_order_across_processes():
    """OneOf(tuple({...})) took the order of a set, which string hash randomization changes
    in every process, so ta.defaults() listed cpr's choices differently run to run."""
    script = (
        "import json, pandas_ta_classic as ta\n"
        "from tests.contracts import INDICATORS\n"
        "out = {}\n"
        "for name in INDICATORS:\n"
        "    try:\n"
        "        out[name] = {p: d.get('choices') for p, d in ta.defaults(name).items() if 'choices' in d}\n"
        "    except ValueError:\n"
        "        pass\n"
        "print(json.dumps(out, sort_keys=True))\n"
    )
    runs = [
        subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env={**os.environ, "PYTHONHASHSEED": seed}).stdout
        for seed in ("1", "2")
    ]
    assert runs[0] == runs[1]
