"""Isolation Forest anomaly detection for three granularities: business-day, category-day and product-day.

Detection rule (the same for every model)
1. Candidate: the Isolation Forest score is within the model's top-percentile cut-off (business 3 %, category 2 %,
   product 0.5 % of the scored rows). The score measures how easily a row is isolated across all its features
   together; it is unitless and only comparable within one model, so it is used as a percentile.
2. Evidence: at least one feature deviates from the entity's own history by |robust z| >= 3.
   A candidate without such a feature is not reported (it cannot be explained), only counted in the evaluation.
3. Severity, an absolute rule on the largest |robust z| among the evidence features:
   High >= 5, Medium >= 4, Low >= 3. Levels are never forced; a model may report no High anomaly.

Severity measures STATISTICAL deviation from the entity's own history. It is not a confirmed problem and not a
measure of financial or business impact. Isolation Forest scores are unsupervised; there are no verified labels.
"""

import hashlib

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from ml.features import METRICS, model_matrix

EVIDENCE_Z = 3.0
SEVERITY_RULE = (("high", 5.0), ("medium", 4.0), ("low", 3.0))
CANDIDATE_RATES = {"business": 0.03, "category": 0.02, "product": 0.005}
SENSITIVITY_FACTORS = (0.5, 1.0, 2.0, 4.0)
STABILITY_SEEDS = (0, 1, 2, 3, 4)
IF_PARAMS = {"n_estimators": 200, "max_samples": "auto", "contamination": "auto", "n_jobs": 1}


def severity(max_abs_z: float):
    for level, threshold in SEVERITY_RULE:
        if max_abs_z >= threshold:
            return level
    return None


def fit_isolation_forest(matrix: np.ndarray, seed: int = 0) -> IsolationForest:
    return IsolationForest(random_state=seed, **IF_PARAMS).fit(matrix)


def anomaly_scores(model: IsolationForest, matrix: np.ndarray) -> np.ndarray:
    """Higher = more anomalous (the negated score_samples)."""
    return -model.score_samples(matrix)


def percentile_rank(scores: np.ndarray) -> np.ndarray:
    """Share of rows with a score <= each row's score (1.0 = the most anomalous row)."""
    order = pd.Series(scores).rank(method="max", pct=True)
    return order.to_numpy()


def detect(frame: pd.DataFrame, z_cols: list, scores: np.ndarray, rate: float) -> pd.DataFrame:
    """Apply the candidate, evidence and severity rules to scored rows (same index as `frame`)."""
    out = frame.copy()
    out["score"] = scores
    out["score_percentile"] = percentile_rank(scores)
    out["candidate"] = out["score_percentile"] > 1.0 - rate
    absz = out[z_cols].abs()
    out["max_abs_z"] = absz.max(axis=1, skipna=True).fillna(0.0)
    out["evidence"] = out["max_abs_z"] >= EVIDENCE_Z
    out["flagged"] = out["candidate"] & out["evidence"]
    out["severity"] = [severity(z) if f else None for z, f in zip(out["max_abs_z"], out["flagged"])]
    return out


# ------------------------------------------------------------ explanations

def _fmt(value, unit) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    if unit == "₹":
        a = abs(value)
        sign = "-" if value < 0 else ""
        if a >= 1e7:
            return f"{sign}₹{a / 1e7:.2f} Cr"
        if a >= 1e5:
            return f"{sign}₹{a / 1e5:.2f} L"
        return f"{sign}₹{a:,.0f}"
    if unit == "fraction":
        return f"{value * 100:.1f}%"
    if unit == "count":
        return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"
    return f"{value:.2f}×"


def deviations(row: pd.Series, metrics: list) -> list:
    """The evidence features (|z| >= 3) of one row, strongest first, with observed and reference values."""
    items = []
    for m in metrics:
        z = row.get(f"z_{m}")
        if z is None or not np.isfinite(z) or abs(z) < EVIDENCE_Z:
            continue
        label, unit, reference_kind = METRICS[m]
        observed = row.get(m)
        reference = row.get(f"ref_{m}")
        observed = float(observed) if observed is not None and pd.notna(observed) else None
        reference = float(reference) if reference is not None and pd.notna(reference) else None
        items.append({"metric": m, "label": label, "unit": unit, "observed": observed, "reference": reference,
                      "reference_kind": reference_kind, "z": float(z), "direction": "above" if z > 0 else "below"})
    return sorted(items, key=lambda d: -abs(d["z"]))


def explain(entity_label: str, items: list, context: list) -> str:
    parts = []
    for d in items[:3]:
        if d["reference"] is not None:
            parts.append(f"{d['label']} was {_fmt(d['observed'], d['unit'])}, {d['direction']} the usual "
                         f"{_fmt(d['reference'], d['unit'])} ({d['reference_kind']}; robust z {d['z']:+.1f})")
        else:
            parts.append(f"{d['label']} was {_fmt(d['observed'], d['unit'])} (robust z {d['z']:+.1f})")
    text = f"{entity_label}: " + "; ".join(parts) + "."
    if context:
        text += " " + " ".join(context)
    return text


def anomaly_id(entity_type: str, entity_id: str, date) -> str:
    raw = f"{entity_type}|{entity_id}|{pd.Timestamp(date).date().isoformat()}"
    return entity_type[:3] + "-" + hashlib.sha256(raw.encode()).hexdigest()[:12]


def records(detected: pd.DataFrame, metrics: list) -> list:
    """One JSON-ready record per flagged row."""
    out = []
    for _, row in detected[detected["flagged"]].iterrows():
        items = deviations(row, metrics)
        context = []
        if row["entity_type"] == "product" and row.get("stockout_flag", 0) >= 1:
            context.append("The product was out of stock that day, so low sales are not treated as a demand drop.")
        if row["entity_type"] == "business":
            label = "Business"
        elif row["entity_type"] == "category":
            label = f"Category {row['entity_id']}"
        else:
            label = f"Product {row['entity_id']}" + (f" ({row['category']})" if pd.notna(row.get("category")) else "")
        top = items[0] if items else None
        out.append({
            "id": anomaly_id(row["entity_type"], row["entity_id"], row["date"]),
            "entity_type": row["entity_type"], "entity_id": str(row["entity_id"]),
            "category": (str(row["entity_id"]) if row["entity_type"] == "category"
                         else (str(row["category"]) if "category" in row and pd.notna(row["category"]) else None)),
            "date": pd.Timestamp(row["date"]).date().isoformat(),
            "metric": top["metric"] if top else None, "metric_label": top["label"] if top else None,
            "observed": top["observed"] if top else None, "reference": top["reference"] if top else None,
            "reference_kind": top["reference_kind"] if top else None, "unit": top["unit"] if top else None,
            "score": float(row["score"]), "score_percentile": float(row["score_percentile"]),
            "max_abs_z": float(row["max_abs_z"]), "severity": row["severity"],
            "deviations": items, "explanation": explain(label, items, context),
        })
    return out


# ------------------------------------------------------------ evaluation

def summarize(detected: pd.DataFrame) -> dict:
    scored = detected
    flagged = scored[scored["flagged"]]
    q = np.quantile(scored["score"], [0.5, 0.9, 0.95, 0.99, 0.995, 1.0]).tolist() if len(scored) else []
    return {
        "rows_scored": len(scored), "candidates": int(scored["candidate"].sum()),
        "candidates_without_evidence": int((scored["candidate"] & ~scored["evidence"]).sum()),
        "rows_with_evidence_but_normal_score": int((~scored["candidate"] & scored["evidence"]).sum()),
        "flagged": len(flagged),
        "by_severity": {level: int((flagged["severity"] == level).sum()) for level, _ in SEVERITY_RULE},
        "score_quantiles": dict(zip(["p50", "p90", "p95", "p99", "p99_5", "max"], q)),
        "flag_rate": float(len(flagged) / len(scored)) if len(scored) else 0.0,
    }


def jaccard(a: set, b: set):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def sensitivity(frame: pd.DataFrame, z_cols: list, scores: np.ndarray, base_rate: float) -> list:
    base = set(frame.index[detect(frame, z_cols, scores, base_rate)["flagged"]])
    out = []
    for factor in SENSITIVITY_FACTORS:
        rate = base_rate * factor
        d = detect(frame, z_cols, scores, rate)
        flagged = set(d.index[d["flagged"]])
        out.append({"rate": rate, "factor": factor, "flagged": len(flagged),
                    "by_severity": {lv: int((d.loc[list(flagged), "severity"] == lv).sum()) for lv, _ in SEVERITY_RULE},
                    "overlap_with_chosen_rate": jaccard(flagged, base)})
    return out


def stability(frame: pd.DataFrame, z_cols: list, matrix: np.ndarray, rate: float) -> dict:
    sets = []
    for seed in STABILITY_SEEDS:
        model = fit_isolation_forest(matrix, seed)
        d = detect(frame, z_cols, anomaly_scores(model, matrix), rate)
        sets.append(set(frame.index[d["flagged"]]))
    pairs = [jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    return {"seeds": list(STABILITY_SEEDS), "flagged_per_seed": [len(s) for s in sets],
            "mean_pairwise_jaccard": float(np.mean(pairs)) if pairs else 1.0,
            "min_pairwise_jaccard": float(np.min(pairs)) if pairs else 1.0,
            "flagged_by_every_seed": len(set.intersection(*sets)) if sets else 0}


def run_model(frame: pd.DataFrame, z_cols: list, inputs: list, entity_type: str, seed: int = 0) -> dict:
    """Fit, score, detect and evaluate one granularity. Returns the model, detected rows and evaluation."""
    scored = frame[frame["scorable"]].copy()
    matrix = model_matrix(scored, inputs)
    model = fit_isolation_forest(matrix, seed)
    scores = anomaly_scores(model, matrix)
    rate = CANDIDATE_RATES[entity_type]
    detected = detect(scored, z_cols, scores, rate)
    metrics = [c[2:] for c in z_cols]
    return {
        "model": model, "detected": detected, "records": records(detected, metrics), "inputs": inputs,
        "evaluation": {"candidate_rate": rate, **summarize(detected),
                       "sensitivity": sensitivity(scored, z_cols, scores, rate),
                       "stability": stability(scored, z_cols, matrix, rate)},
    }
