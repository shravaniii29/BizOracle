"""Forecast error metrics in plain Python (no dependency on the production ML code).

Conventions match the training report so the two can be compared:
- error = actual - predicted for MAE, RMSE, R² and WAPE;
- R² is None when the actuals have no variance;
- WAPE = Σ|error| / Σ|actual| (None when Σ|actual| is 0).

Added here:
- bias = mean(predicted - actual): positive means the method over-forecasts;
- bias_pct = Σ(predicted - actual) / Σ actual;
- MAPE = mean(|error| / actual), only when every actual is strictly positive; otherwise None with a reason.
"""

import math


def _pairs(actual, predicted):
    """Pairs where both values are finite numbers (the training report drops the same rows)."""
    out = []
    for a, p in zip(actual, predicted, strict=True):
        if a is None or p is None:
            continue
        a, p = float(a), float(p)
        if math.isfinite(a) and math.isfinite(p):
            out.append((a, p))
    return out


def forecast_metrics(actual, predicted) -> dict:
    pairs = _pairs(actual, predicted)
    n = len(pairs)
    if not n:
        return {"n": 0, "mae": None, "rmse": None, "r2": None, "wape": None, "bias": None, "bias_pct": None,
                "mape": None, "mape_note": "no valid pairs"}
    errors = [a - p for a, p in pairs]
    actuals = [a for a, _ in pairs]
    mean_actual = sum(actuals) / n
    ss_tot = sum((a - mean_actual) ** 2 for a in actuals)
    ss_res = sum(e ** 2 for e in errors)
    abs_actual = sum(abs(a) for a in actuals)
    total_actual = sum(actuals)
    over = sum(p - a for a, p in pairs)
    if all(a > 0 for a in actuals):
        mape, mape_note = sum(abs(e) / a for e, a in zip(errors, actuals, strict=True)) / n, None
    else:
        mape, mape_note = None, "not applicable: some actual values are zero or negative"
    return {
        "n": n,
        "mae": sum(abs(e) for e in errors) / n,
        "rmse": math.sqrt(ss_res / n),
        "r2": (1.0 - ss_res / ss_tot) if ss_tot > 0 else None,
        "wape": (sum(abs(e) for e in errors) / abs_actual) if abs_actual > 0 else None,
        "bias": over / n,
        "bias_pct": (over / total_actual) if total_actual != 0 else None,
        "mape": mape,
        "mape_note": mape_note,
    }


def same(a, b, rel: float = 1e-9, abs_tol: float = 1e-6) -> bool:
    """True when two metric values agree (both None counts as agreeing)."""
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_tol)
