"""BizOracle analytics (Stage 3): trusted KPIs over the validated processed data.

- analytics.data: the only reader of processed data (gate, contract and fingerprint checks, coverage indexes)
- analytics.periods: inclusive periods, ISO weeks, months, completeness and maturity
- analytics.results: KPIResult, SeriesResult, RankingResult with deterministic result_id
- analytics.catalogue: the KPI registry and request validation (compute, compute_series)
- analytics.kpis: revenue (wrapping core.metrics), products and returns KPIs
- analytics.report: command line, python -m analytics.report

Definitions: docs/stage-3-kpi-catalogue.md. Revenue definitions stay in core/metrics.py.
"""
