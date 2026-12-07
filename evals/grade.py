"""Code-based graders for the climate-health NL-to-SQL eval.

Row comparison is shared with the readmission-board eval (same tolerances, same tests).

The grader checks the OUTCOME (the rows the generated SQL returns), not the SQL text. Two queries
written differently are both correct if they return the same answer. What is tolerated:

- different column names, column order, and extra columns the user did not ask for
- row order, unless the task sets order_matters (rankings)
- rounding (floats compared with a small tolerance) and shares given as percents instead of 0-1
- boolean group keys relabelled as text (e.g. high_svi TRUE/FALSE vs 'High'/'Low')

What is not tolerated: a different number of rows, a missing column of the reference answer,
or any value that differs. Every failure gets one category so failures can be counted.
"""
from __future__ import annotations

import datetime as dt
import itertools
import math

import pandas as pd

# Failure categories, in the order they are checked.
PASS = "pass"
EMPTY_OUTPUT = "empty_output"        # model returned nothing usable
OVER_REFUSAL = "over_refusal"        # said CANNOT_ANSWER to an answerable question
UNDER_REFUSAL = "under_refusal"      # wrote SQL for a question it should have refused
GUARD_REJECT = "guard_reject"        # SQL blocked by sqlguard
EXEC_ERROR = "exec_error"            # SQL failed in DuckDB (bad column, syntax...)
TIMEOUT = "timeout"
WRONG_ROW_COUNT = "wrong_row_count"
WRONG_VALUES = "wrong_values"        # right shape, wrong numbers or entities

ABS_TOL, REL_TOL = 0.006, 1e-3


def is_refusal(text: str) -> bool:
    return (text or "").strip().upper().startswith("CANNOT_ANSWER")


# ---------------------------------------------------------------- value normalisation
def _norm(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (bool,)) or type(v).__name__ == "bool_":
        return bool(v)
    if isinstance(v, (int,)) or type(v).__name__.startswith(("int", "uint")):
        return int(v)
    if isinstance(v, float) or type(v).__name__.startswith("float"):
        f = float(v)
        return int(f) if f.is_integer() else f
    if hasattr(v, "is_integer") and not isinstance(v, str):  # Decimal
        f = float(v)
        return int(f) if f.is_integer() else f
    if isinstance(v, (pd.Timestamp, dt.datetime)):
        return pd.Timestamp(v).date().isoformat()
    if isinstance(v, dt.date):
        return v.isoformat()
    return str(v).strip()


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if _num(a) and _num(b):
        return abs(a - b) <= max(ABS_TOL, REL_TOL * max(abs(a), abs(b)))
    if isinstance(a, str) and isinstance(b, str):
        return a.casefold() == b.casefold()
    return a == b


def _sort_key(v):
    # Sort on exact values. Rounding here would make near-equal values (0.6939, 0.6863 -> 0.69) tie,
    # and their order would then depend on the database's row order, which is not deterministic.
    # Rounding a model applies to its output cannot reverse an order, so exact sorting still lines up.
    if v is None:
        return (0, 0.0, "")
    if _num(v):
        return (1, float(v), "")
    return (2, 0.0, str(v).casefold())


def _columns(df: pd.DataFrame) -> list[list]:
    return [[_norm(x) for x in df.iloc[:, j].tolist()] for j in range(df.shape[1])]


# ---------------------------------------------------------------- column transforms
def _variants(ref_col: list, pred_col: list):
    """Yield versions of pred_col that may legitimately equal ref_col."""
    yield pred_col
    ref_nums = [x for x in ref_col if x is not None]
    pred_nums = [x for x in pred_col if x is not None]
    if ref_nums and all(_num(x) for x in ref_nums) and pred_nums and all(_num(x) for x in pred_nums):
        if all(0 <= x <= 1 for x in ref_nums) and any(x > 1 for x in pred_nums):
            yield [None if x is None else x / 100 for x in pred_col]  # percent vs share
    if ref_nums and all(isinstance(x, bool) for x in ref_nums):
        # Boolean group key relabelled as text or 0/1 ('High SVI'/'Low SVI'). Rows may be in any order,
        # so the label mapping cannot be read off row by row: yield every one-to-one mapping and let
        # the row alignment check in compare_results pick the one that fits.
        key = lambda p: p.casefold() if isinstance(p, str) else p
        labels = sorted({key(p) for p in pred_col if p is not None}, key=str)
        values = sorted({r for r in ref_col if r is not None})
        if len(labels) == len(values) <= 3:
            for perm in itertools.permutations(values):
                m = dict(zip(labels, perm))
                yield [None if p is None else m[key(p)] for p in pred_col]


def _multiset_close(a: list, b: list) -> bool:
    return len(a) == len(b) and all(_close(x, y) for x, y in
                                   zip(sorted(a, key=_sort_key), sorted(b, key=_sort_key)))


def _seq_close(a: list, b: list) -> bool:
    return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))


# ---------------------------------------------------------------- result comparison
def compare_results(ref: pd.DataFrame, pred: pd.DataFrame, order_matters: bool = False) -> dict:
    """Compare two result sets. Returns {passed, score, category, detail}.

    score is partial credit: share of reference columns found in the prediction (0 if row counts differ).
    """
    if len(ref) != len(pred):
        return {"passed": False, "score": 0.0, "category": WRONG_ROW_COUNT,
                "detail": f"expected {len(ref)} rows, got {len(pred)}"}
    ref_cols, pred_cols = _columns(ref), _columns(pred)
    col_ok = _seq_close if order_matters else _multiset_close

    # candidates[i] = list of (pred_index, transformed_pred_column) that match ref column i on their own
    candidates = []
    for rc in ref_cols:
        cands = []
        for j, pc in enumerate(pred_cols):
            for variant in _variants(rc, pc):
                if col_ok(rc, variant):
                    cands.append((j, variant))  # keep every fitting variant; row alignment decides
        candidates.append(cands)
    found = sum(1 for c in candidates if c)
    score = found / len(ref_cols) if ref_cols else 1.0
    if found < len(ref_cols):
        missing = [ref.columns[i] for i, c in enumerate(candidates) if not c]
        return {"passed": False, "score": score, "category": WRONG_VALUES,
                "detail": f"no matching column for reference column(s): {', '.join(map(str, missing))}"}

    # Columns match one by one; now check they line up row by row (same rows, not just same values).
    ref_rows = list(zip(*ref_cols)) if ref_cols else []
    for combo in itertools.islice(itertools.product(*candidates), 200):
        if len({j for j, _ in combo}) != len(combo):
            continue  # one prediction column cannot stand in for two reference columns
        pred_rows = list(zip(*[col for _, col in combo]))
        if order_matters:
            ok = all(all(_close(a, b) for a, b in zip(r, p)) for r, p in zip(ref_rows, pred_rows))
        else:
            key = lambda row: tuple(_sort_key(v) for v in row)
            ok = all(all(_close(a, b) for a, b in zip(r, p))
                     for r, p in zip(sorted(ref_rows, key=key), sorted(pred_rows, key=key)))
        if ok:
            return {"passed": True, "score": 1.0, "category": PASS, "detail": ""}
    return {"passed": False, "score": score, "category": WRONG_VALUES,
            "detail": "every column has the right values but rows do not line up (wrong pairing or order)"}


# ---------------------------------------------------------------- one trial
def classify_failure(sql: str | None, error: str | None) -> str:
    """Category for a query that produced no result."""
    from nlsql import guard
    if not (sql or "").strip():
        return EMPTY_OUTPUT
    ok, _ = guard(sql)
    if not ok:
        return GUARD_REJECT
    if error and ("exceeded" in error.lower() or "timeout" in error.lower()):
        return TIMEOUT
    return EXEC_ERROR


def grade_answer(task: dict, refused: bool, sql: str | None, df, error: str | None, ref) -> dict:
    """Grade what the user ends up seeing: a refusal, an error, or a result table."""
    if task["expect"] == "refuse":
        if refused:
            return {"passed": True, "score": 1.0, "category": PASS, "detail": ""}
        return {"passed": False, "score": 0.0, "category": UNDER_REFUSAL,
                "detail": "answered an out-of-scope question instead of CANNOT_ANSWER"}
    if refused:
        return {"passed": False, "score": 0.0, "category": OVER_REFUSAL, "detail": (error or "")[:300]}
    if df is None:
        return {"passed": False, "score": 0.0, "category": classify_failure(sql, error), "detail": (error or "")[:300]}
    return compare_results(ref, df, task.get("order_matters", False))


def run_sql_safely(con, sql: str):
    """(df, error) through the app's own guard, row limit and timeout."""
    from nlsql import execute
    try:
        return execute(con, sql), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
