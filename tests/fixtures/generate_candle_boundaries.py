"""Generate the candle boundary cases: bars on both sides of a pattern's thresholds.

TA-Lib's predicate tapes (``talib_candle_tapes.json``) flip each condition
of a pattern by a wide margin. A threshold off by one ulp, ``<`` for
``<=``, or a window or average taken one bar off passes them. This script
builds the bars that decide those:

1. **Seeds.** Windows on which TA-Lib's pattern fires on the last bar,
   cut to the first bar it can fire on (its lookback plus one bar): from
   ``SPY_D`` rounded to whole and half dollars, from seeded random integer
   prices, and from the tapes, which hold the patterns market data never
   shows.
2. **Flips.** Every open, high, low and close of every bar is moved up and
   down in half-tick steps until TA-Lib's answer on the last bar changes,
   and the flip is bisected down to two adjacent floats. Both sides are
   cases, with TA-Lib's output as the expectation.
3. **Reduction.** The mutants ``tools/mutate.py`` makes of each pattern
   module, less those the tapes kill, are run against the cases. The
   smallest set of cases that kills every mutant any case kills is kept,
   each with the case on the other side of its flip, so the fixture holds
   pairs: the pattern fires on one bar of a pair and not on the other.
   Every pattern keeps at least one pair, also one whose mutants the tapes
   all kill.

A case on which the native pattern disagrees with TA-Lib is not used to
kill mutants; one pair of each such pattern is kept and marked ``known``,
so the test lists the difference (an xfail with its reason) until it is
fixed.

Run from the repository root with TA-Lib installed, numba compiled out so the
mutants can be loaded as plain Python:

    NUMBA_DISABLE_JIT=1 python -m tests.fixtures.generate_candle_boundaries

This overwrites ``tests/fixtures/candle_boundaries.json``.
"""

import importlib.util
import json
import os
import sys
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import pandas_ta_classic as ta
from tests.contracts import spy

_ROOT = Path(__file__).resolve().parents[2]
_OUT_PATH = Path(__file__).parent / "candle_boundaries.json"
_TAPES = Path(__file__).parent / "talib_candle_tapes.json"
_NO_TWIN = {"inside"}  # no CDLINSIDE in TA-Lib
_SEEDS = 6  # seeds of each sign per data source
_STEPS = 12  # half ticks tried in each direction
_PAIR = {"before": "after", "after": "before", "step before": "step after", "step after": "step before"}

_spec = importlib.util.spec_from_file_location("mutate", _ROOT / "tools" / "mutate.py")
mutate = importlib.util.module_from_spec(_spec)
sys.modules["mutate"] = mutate
_spec.loader.exec_module(mutate)


def _sources() -> list[tuple[float, np.ndarray]]:
    """(tick, OHLC rows) of the data the seeds are taken from."""
    df = spy().astype(float)
    out = []
    for tick in (1.0, 0.5):
        o, h, l, c = ((df[k] / tick).round() * tick for k in ("open", "high", "low", "close"))
        out.append((tick, np.array([o, np.maximum(h, np.maximum(o, c)), np.minimum(l, np.minimum(o, c)), c])))
    rng = np.random.default_rng(11)
    n = 20000
    mid = 50 + np.cumsum(rng.integers(-2, 3, n))
    o = mid + rng.integers(-3, 4, n)
    c = mid + rng.integers(-3, 4, n)
    out.append((1.0, np.array([o, np.maximum(o, c) + rng.integers(0, 3, n), np.minimum(o, c) - rng.integers(0, 3, n), c], dtype=float)))
    return out


def _valid(bars: np.ndarray) -> bool:
    return bool(np.all(bars[1] >= np.maximum(bars[0], bars[3])) and np.all(bars[2] <= np.minimum(bars[0], bars[3])))


def _moved(bars: np.ndarray, field: int, bar: int, value: float) -> np.ndarray:
    """*bars* with one value set, the high and low widened to keep the candle valid."""
    out = bars.copy()
    out[field, bar] = value
    if field != 1:
        out[1, bar] = max(out[1, bar], out[0, bar], out[3, bar])
    if field != 2:
        out[2, bar] = min(out[2, bar], out[0, bar], out[3, bar])
    return out


def _candidates(pattern: str, sources, tapes) -> list[dict]:
    import talib
    from talib import abstract

    name = f"CDL{pattern.upper()}"
    fn = getattr(talib, name)
    lookback = abstract.Function(name).lookback

    def last(bars):
        return fn(bars[0], bars[1], bars[2], bars[3])[-1]

    seeds = []
    for tick, rows in sources:
        result = fn(rows[0], rows[1], rows[2], rows[3])
        hits = np.flatnonzero(result[lookback:]) + lookback
        for sign in (1, -1):
            signed = hits[np.sign(result[hits]) == sign]
            for p in signed[np.linspace(0, len(signed) - 1, min(len(signed), _SEEDS), dtype=int)] if len(signed) else []:
                seeds.append((tick, rows[:, p - lookback : p + 1].copy()))
    for tape in tapes.get(pattern, []):
        rows = np.array([tape[k] for k in ("open", "high", "low", "close")], dtype=float)
        hits = np.flatnonzero(np.asarray(tape["expected"])[lookback:]) + lookback
        for p in hits[np.linspace(0, len(hits) - 1, min(len(hits), 2 * _SEEDS), dtype=int)] if len(hits) else []:
            seeds.append((1.0, rows[:, p - lookback : p + 1].copy()))

    found, group = [], 0
    for tick, seed in seeds:
        base = last(seed)
        group += 1
        found.append((seed, group, "seed", "fires"))
        for bar in range(seed.shape[1]):
            for field in range(4):
                for direction in (1.0, -1.0):
                    prev = seed
                    for step in range(1, _STEPS + 1):
                        moved = _moved(seed, field, bar, seed[field, bar] + direction * step * tick / 2)
                        if not _valid(moved):
                            break
                        if last(moved) != base:
                            a, b = prev, moved
                            lo, hi = prev[field, bar], moved[field, bar]
                            for _ in range(80):
                                mid = (lo + hi) / 2
                                if mid in (lo, hi):
                                    break
                                m = _moved(a, field, bar, mid)
                                if not _valid(m):
                                    break
                                if last(m) == base:
                                    lo, a = mid, m
                                else:
                                    hi, b = mid, m
                            group += 1
                            what = f"bar {bar - seed.shape[1] + 1} {'OHLC'[field]} {'up' if direction > 0 else 'down'}"
                            found += [
                                (prev, group, "step before", what),
                                (moved, group, "step after", what),
                                (a, group, "before", what),
                                (b, group, "after", what),
                            ]
                            break
                        prev = moved
    seen, cases = set(), []
    for bars, grp, side, what in found:
        # a case on the flip is kept even when another flip reached the same bars: dropping it lost its pair
        if side in ("before", "after") or bars.tobytes() not in seen:
            seen.add(bars.tobytes())
            cases.append({"bars": bars, "expected": fn(bars[0], bars[1], bars[2], bars[3]).astype(float), "group": grp, "side": side, "what": what})
    return cases


def _native(fn, bars: np.ndarray) -> np.ndarray:
    index = pd.RangeIndex(bars.shape[1])
    result = fn(*(pd.Series(bars[k], index=index) for k in range(4)))
    return np.nan_to_num(np.asarray(result.iloc[:, 0] if isinstance(result, pd.DataFrame) else result, dtype=float))


def _mutant_function(pattern: str, source: str):
    module = types.ModuleType(f"pandas_ta_classic.candles.cdl_{pattern}")
    module.__package__ = "pandas_ta_classic.candles"
    exec(compile(source, f"cdl_{pattern}.py", "exec"), module.__dict__)  # noqa: S102 -- a mutant of the package's own source
    return getattr(module, f"cdl_{pattern}")


def _kills(task) -> tuple[int, list[int]]:
    """(mutant number, the cases it fails) of one pattern's mutant; None when a tape kills it."""
    pattern, number, source, cases, tapes, first_only = task
    try:
        fn = _mutant_function(pattern, source)
        for tape in tapes:
            options = {"penetration": tape["penetration"]} if "penetration" in tape else {}
            bars = np.array([tape[k] for k in ("open", "high", "low", "close")], dtype=float)
            if not np.array_equal(_native(lambda *s, o=options: fn(*s, **o), bars), np.asarray(tape["expected"], dtype=float)):
                return number, None
    except Exception:  # noqa: BLE001 -- a mutant that cannot run is killed by the tests already
        return number, None
    out = []
    for n, case in cases:
        try:
            wrong = not np.array_equal(_native(fn, case["bars"]), case["expected"])
        except Exception:  # noqa: BLE001 -- a mutant that raises on the case fails it
            wrong = True
        if wrong:
            out.append(n)
            if first_only:
                break
    return number, out


def _select(pattern: str, cases: list[dict], tapes: list[dict], pool) -> tuple[list[int], list[int]]:
    """(the chosen case numbers, the numbers of cases native gets wrong)."""

    def native(*series):
        return ta.cdl_pattern(*series, name=pattern)

    known = [n for n, c in enumerate(cases) if not np.array_equal(_native(native, c["bars"]), c["expected"])]
    usable = [(n, c) for n, c in enumerate(cases) if n not in known]
    source = (_ROOT / "pandas_ta_classic" / "candles" / f"cdl_{pattern}.py").read_text(encoding="utf-8")
    mutants = [m.apply(source) for m in mutate.generate(source)]
    first = dict(pool.map(_kills, [(pattern, i, s, usable, tapes, True) for i, s in enumerate(mutants)], chunksize=4))
    candidates = {n for kills in first.values() if kills for n in kills}
    groups = {cases[n]["group"] for n in candidates}
    candidates |= {n for n, _ in usable if cases[n]["group"] in groups and cases[n]["side"] in ("before", "after")}
    subset = [(n, c) for n, c in usable if n in candidates]
    alive = [i for i, kills in first.items() if kills]
    need = dict(pool.map(_kills, [(pattern, i, mutants[i], subset, tapes, False) for i in alive], chunksize=4))
    need = {i: set(k) for i, k in need.items() if k}
    chosen = []
    while need:
        best = max(sorted(candidates), key=lambda n: (sum(n in s for s in need.values()), cases[n]["side"] in ("before", "after")))
        chosen.append(best)
        need = {i: s for i, s in need.items() if best not in s}
    picked = set(chosen)
    for n in chosen:
        if cases[n]["side"] in _PAIR:
            picked |= {m for m, c in enumerate(cases) if c["group"] == cases[n]["group"] and c["side"] == _PAIR[cases[n]["side"]]}
    if known:
        grp = cases[known[0]]["group"]
        picked |= {m for m, c in enumerate(cases) if c["group"] == grp and c["side"] in ("before", "after")}
    # Every pattern keeps at least one pair on its threshold, also when the tapes kill all its mutants,
    # so a pattern added later is covered from the start and the test can require it.
    if not any(cases[n]["side"] in ("before", "after") for n in picked):
        grp = next(c["group"] for n, c in usable if c["side"] == "before")
        picked |= {m for m, c in enumerate(cases) if c["group"] == grp and c["side"] in ("before", "after")}
    return sorted(picked), known


def main() -> None:
    if os.environ.get("NUMBA_DISABLE_JIT") != "1":
        raise SystemExit("run with NUMBA_DISABLE_JIT=1: the mutants are loaded as plain Python")
    tapes: dict[str, list[dict]] = defaultdict(list)
    for tape in json.loads(_TAPES.read_text(encoding="utf-8"))["tapes"]:
        tapes[tape["pattern"]].append(tape)
    sources = _sources()
    out = []
    with ProcessPoolExecutor() as pool:
        for pattern in sorted(set(ta.ALL_PATTERNS) - _NO_TWIN):
            cases = _candidates(pattern, sources, tapes)
            picked, known = _select(pattern, cases, tapes[pattern], pool)
            for n in picked:
                c = cases[n]
                row = {"pattern": pattern, "pair": c["group"], "side": c["side"], "what": c["what"]}
                row.update({k: c["bars"][i].tolist() for i, k in enumerate(("open", "high", "low", "close"))})
                row["expected"] = c["expected"].astype(int).tolist()
                if n in known:
                    row["known"] = True
                out.append(row)
            print(f"{pattern}: {len(cases)} candidates, {len(picked)} kept", flush=True)
    import talib

    header = {"talib": talib.__ta_version__.decode().split()[0], "generator": "tests/fixtures/generate_candle_boundaries.py"}
    lines = ",\n".join(json.dumps(row, separators=(",", ":")) for row in out)
    _OUT_PATH.write_text(f'{{"source":{json.dumps(header)},\n"cases":[\n{lines}\n]}}\n', encoding="utf-8")
    print(f"{len(out)} cases, {sum(len(r['expected']) for r in out)} bars -> {_OUT_PATH}")


if __name__ == "__main__":
    main()
