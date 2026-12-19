# Module 7 — Four-Pillar Model Monitoring

- **Modules:** `monitoring.py` (replay across 3 normal batches + 2 controlled stress shifts) & `batch.py` (CLI for incoming feature CSVs and optional delayed labels).
- **Walkthrough notebook:** `notebooks/04_model_monitoring_and_governance.ipynb`
- **Four pillars:** Input feature drift (PSI/TV), prediction score drift (PSI), clustering stability (persona share TV & p95 centroid distance ratio), and delayed-label quality (F1 drop > 0.10 on ≥ 200 labels, ≥ 30/class).
- **Batch CLI:** `python monitor_batch.py incoming_features.csv --labels delayed_labels.csv --output reports/incoming_YYYYMMDD`
