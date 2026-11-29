"""Candle patterns against TA-Lib on both sides of their thresholds.

``test_talib_candle_tapes.py`` flips each condition of a pattern by a wide
margin; a threshold one ulp off, ``<`` for ``<=``, or an average taken one bar
off passes it. ``tests/fixtures/candle_boundaries.json`` holds pairs of short
windows that differ in one value, bisected to adjacent floats, on which TA-Lib
fires on one and not the other, cut so the pattern fires on the first bar it
can. ``generate_candle_boundaries.py`` builds them and keeps the fewest that
kill the mutants of each pattern module the tapes leave alive. TA-Lib's output
is frozen with them, so the test runs without TA-Lib.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pandas_ta_classic as ta

_FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "candle_boundaries.json").read_text(encoding="utf-8"))
CASES = _FIXTURE["cases"]
NO_TWIN = {"inside": "TA-Lib has no CDLINSIDE"}

# Patterns the generator found native to differ from TA-Lib on (cases marked "known"), with the reason.
# morningstar and morningdojistar were here until the bullish penetration line was rounded once (fma).
KNOWN: dict[str, str] = {}


def _params():
    rows = []
    for n, case in enumerate(CASES):
        marks = [pytest.mark.xfail(strict=True, reason=KNOWN[case["pattern"]])] if case.get("known") else []
        rows.append(pytest.param(case, id=f"{case['pattern']}-{n}-{case['side'].replace(' ', '_')}", marks=marks))
    return rows


def test_every_pattern_has_a_pair_on_its_threshold():
    """Each pattern with a TA-Lib counterpart has a pair of windows that TA-Lib decides apart on the last
    bar, so a new pattern fails here until the fixture is regenerated with it."""
    pairs: dict[tuple[str, int], dict[str, int]] = {}
    for case in CASES:
        if case["side"] in ("before", "after"):
            pairs.setdefault((case["pattern"], case["pair"]), {})[case["side"]] = case["expected"][-1]
    decided = {pattern for (pattern, _), sides in pairs.items() if len(sides) == 2 and sides["before"] != sides["after"]}
    assert sorted(set(ta.ALL_PATTERNS) - decided) == sorted(NO_TWIN)


def test_the_known_differences_are_listed():
    assert {case["pattern"] for case in CASES if case.get("known")} == set(KNOWN)


@pytest.mark.parametrize("case", _params())
def test_a_pattern_matches_talib_at_its_threshold(case):
    index = pd.RangeIndex(len(case["expected"]))
    open_, high, low, close = (pd.Series(case[key], index=index, dtype=float) for key in ("open", "high", "low", "close"))
    result = ta.cdl_pattern(open_, high, low, close, name=case["pattern"]).iloc[:, 0].to_numpy()
    expected = np.asarray(case["expected"], dtype=float)
    wrong = np.flatnonzero(result != expected)
    assert (
        not wrong.size
    ), f"cdl_{case['pattern']} ({case['side']}, {case['what']}): bars {wrong.tolist()} read {result[wrong].tolist()}, TA-Lib {expected[wrong].tolist()}"
