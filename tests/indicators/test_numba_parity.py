"""The numba JIT path and the pure-Python fallback must publish the same numbers.

``@njit`` kernels run compiled when numba is installed and as plain Python
otherwise, so users with the ``performance`` extra run different code from a
default install. This compares every registered indicator and every candle
pattern, at default arguments on the SPY sample, between the JIT run (this
process) and a ``NUMBA_DISABLE_JIT=1`` run (a subprocess, because the flag is
read when numba is imported).

It also compares calls in which one input is shorter than the others. A compiled
loop does not check its bounds: where plain Python raises ``IndexError``, it reads
whatever lies in memory behind the shorter array and publishes that.

Floating-point reassociation in compiled code allows ulp-level differences
(4.3e-16 relative was the largest measured), so the tolerance is 1e-12.
Skipped when numba is not installed; the ``testing-numba`` CI job installs it.
"""

import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")

import pandas_ta_classic as ta
from tests.contracts import INDICATORS, NOT_OHLCV, call, inputs, spy

ROOT = Path(__file__).parents[2]


def compute_all() -> dict:
    """Every indicator and candle pattern at defaults, flattened to float arrays."""
    df = spy()
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in sorted(set(INDICATORS) - NOT_OHLCV):
            frame = call(name, df)
            for col in frame.columns:
                out[f"{name}:{col}"] = frame[col].to_numpy(float, na_value=np.nan)
        for pattern in ta.ALL_PATTERNS:
            result = ta.cdl_pattern(df.open, df.high, df.low, df.close, name=pattern)
            out[f"cdl:{pattern}"] = result.iloc[:, 0].to_numpy(float, na_value=np.nan)
    return out


def compute_unequal_lengths() -> dict:
    """Every indicator with one input cut at its end or its start, flattened as in compute_all();
    an IndexError is a key of its own."""
    df = spy(400)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in INDICATORS:
            kwargs = inputs(name, df)
            series = [p for p, value in kwargs.items() if isinstance(value, pd.Series)]
            for param in series if len(series) > 1 else []:
                for cut, rows in {"end": slice(250), "start": slice(150, None)}.items():
                    key = f"{name}({param} cut at its {cut})"
                    try:
                        result = getattr(ta, name)(**{**kwargs, param: kwargs[param].iloc[rows]})
                    except IndexError:
                        out[f"{key} raises IndexError"] = np.empty(0)
                        continue
                    frame = result.to_frame() if isinstance(result, pd.Series) else result
                    for i, col in enumerate(frame.columns):
                        out[f"{key}:{i}:{col}"] = frame.iloc[:, i].to_numpy(float, na_value=np.nan)
    return out


@pytest.mark.parametrize("compute", [compute_all, compute_unequal_lengths], ids=lambda f: f.__name__)
def test_jit_matches_pure_python(tmp_path, compute):
    target = tmp_path / "nojit.npz"
    # python -c puts the working directory (the repo root) on sys.path
    script = f"import numpy as np; from tests.indicators.test_numba_parity import {compute.__name__} as compute; np.savez({str(target)!r}, **compute())"
    env = {**os.environ, "NUMBA_DISABLE_JIT": "1"}
    subprocess.run([sys.executable, "-c", script], check=True, env=env, cwd=ROOT)
    nojit = dict(np.load(target))
    jit = compute()
    assert sorted(jit.keys() ^ nojit.keys()) == []
    mismatched = []
    for key, a in jit.items():
        b = nojit[key]
        if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)) or not np.allclose(a, b, rtol=1e-12, atol=0, equal_nan=True):
            mismatched.append(key)
    assert not mismatched, f"JIT and pure-Python results differ: {mismatched}"
