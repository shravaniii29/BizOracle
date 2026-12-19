"""BizOracle ML stage: XGBoost sales forecasting and Isolation Forest anomaly detection.

Inputs are the verified daily marts (analytics.marts) and the processed expenses, read through analytics.data.
Models are trained by `python -m ml.training.train` and their outputs are saved under ml/artifacts/<business>/;
the backend serves those saved outputs and never trains.
"""
