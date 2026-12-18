# StreamGuard

Card fraud detection with a chronological evaluation, LightGBM training, ONNX export and paced transaction replay. Live scoring, online feature storage and drift monitoring are in development.

Data: the public [Kaggle credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(284,807 transactions over 48 hours, 492 frauds = 0.173%, features V1–V28 are PCA components).

## Status

| Milestone | What | Status |
|---|---|---|
| M0 | Verified download, shared feature code, time split, EDA | ✅ |
| M1 | LightGBM + logistic baseline, PR-AUC, threshold at precision ≥ 0.90, MLflow tracking | ✅ |
| M2 | ONNX export with parity test, MLflow registry alias `champion` | ✅ |
| M3 | Redpanda producer replaying the stream, scoring consumer, Redis online features | ⏳ |
| M4 | Shadow model, latency benchmark (p50/p99 end to end) | ⏳ |
| M5 | PSI drift monitor and Prometheus metrics | ⏳ |

## Results so far (M1)

Time-ordered split 70/15/15 (no shuffling: the model is always scored on later
transactions than it was trained on). The threshold is set on validation and
the test split is scored once.

| Model | Test PR-AUC | Test ROC-AUC | Test precision / recall at the validation threshold |
|---|---|---|---|
| Logistic regression (same features) | 0.660 | 0.968 | 0.83 / 0.46 (24 of 52 frauds) |
| LightGBM (31 leaves, 365 trees) | **0.752** | 0.973 | 0.80 / 0.75 (39 of 52 frauds, 10 false alarms in 42,721) |

Precision on test (0.80) is below the 0.90 target chosen on validation: the
test split is the last 6 hours of day 2 (hours 42–48) and the score distribution shifts. That
gap is exactly what the M5 drift monitor is for. Full numbers:
`bench/results/m1_metrics.json`.

Notes from building it:
- Accuracy is meaningless here (always "not fraud" scores 99.83%), so PR-AUC is the headline metric.
- With ~400 training frauds, a leaf can hold one or two positives; its tiny hessian gave huge leaf
  values and validation AP collapsed after 1–8 trees. A hessian floor (`min_sum_hessian_in_leaf=1`)
  plus L2 made every grid point stable (validation PR-AUC 0.84–0.86).
- Weighting positives by `sqrt(neg/pos)` did not help over no weighting; the threshold does the rest.

## Serving model (M2)

The LightGBM model is exported to ONNX (`training/export_onnx.py`) and served
with ONNX Runtime, so the scorer needs no LightGBM or training code.

- Parity on 10,000 test rows: max |ONNX − LightGBM| = 8.7e-8, 0 decisions flipped at the threshold
- Single-row scoring: ~8 µs on ONNX Runtime (CPU, 4 cores, one thread per call)
- Registered in MLflow as `streamguard-fraud`; the alias `champion` points at the live version and
  `services/model.py` loads `Scorer.from_registry("champion")`, so promoting a model is an alias move,
  not a deploy

## Features

One definition in `common/features.py`, used by training and (from M3) by the
streaming scorer, so offline and online features cannot drift apart:

- V1–V28 as given, `log_amount`, `hour_of_day`
- `txn_count_60s`: transactions in (t−60 s, t]
- `amount_mean_600s`, `amount_std_600s`, `amount_z_600s`: over 60 ten-second buckets,
  summed in integer cents so the streaming and batch values are bit-identical
- `secs_since_prev`

Tests compare the incremental windows to a brute-force exact-arithmetic reference.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_data.py     # verifies SHA-256, row and fraud counts
pytest -q                           # add -m "not data" to skip the tests that need the CSV
python -m training.train            # grid + baseline, logs to MLflow (sqlite:///mlflow.db)
python -m training.export_onnx      # ONNX + parity check + registry alias champion
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The EDA notebook is `notebooks/01_eda.ipynb` (rebuilt by `scripts/make_eda_notebook.py`).

## Transaction replay

Run `python -m services.replay data/raw/creditcard.csv --rate 500` for local JSON lines. Alternatively use `--speedup 60` to compress a minute of event time into a second. The CSV must already be in event order. Row indices are stable keys for an unchanged input. Labels are excluded.

For Kafka, install the stream extra, create the transactions topic and append `--broker localhost:9092`. The producer requests all in-sync replicas and batches for up to 1 ms. Queue pressure pauses submission. Delivery errors fail the run. Idempotence covers producer retries within one session. Rerunning the file can duplicate records. A multi-partition topic preserves order only within a partition, so a future global feature consumer must merge by event order or use one partition.
