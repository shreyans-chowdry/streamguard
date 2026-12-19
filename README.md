# StreamGuard

Can a streaming fraud classifier reproduce its offline decisions, even after a restart? This project replays a public card dataset through Redpanda, computes time-window features, and scores each transaction with two LightGBM models exported to ONNX. A separate audit reads the decisions back from Kafka and joins labels only after scoring.

**Full replay** · 284,807 ordered transactions, one restart at row 10,000, zero missing or duplicate keys and zero classification differences for either model. The largest live versus offline probability difference was 1.79 × 10⁻⁷. Matching predictions establishes implementation parity. The holdout below measures whether those predictions were right.

## What the models missed

The [ULB credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) has 492 frauds in about 48 hours. We split by time without separating tied timestamps. Training, validation and test contain 199,368, 42,718 and 42,721 transactions respectively. Each threshold maximizes validation recall subject to at least 90% validation precision. Neither maintained 90% precision on the later test period.

| Model | Average precision | Precision | Recall | Fraud caught | Missed | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| Logistic baseline from the [original experiment](bench/results/m1_metrics.json) | .659 | .83 | .46 | 24 | 28 | 5 |
| Champion, 31 leaves | .752 | .796 | .750 | 39 | 13 | 10 |
| Challenger, 15 leaves | .736 | .886 | .750 | 39 | 13 | 5 |

The challenger removed five false alarms at these operating points. Its average precision across thresholds was slightly lower. A paired class-stratified bootstrap of the test rows (200 draws, seed 42) puts the challenger minus champion AP difference between −0.0493 and +0.0003 at the 95% level. This exploratory interval ignores time dependence. Promotion stays manual. A deployment decision needs additional time periods and business costs.

[Training and ONNX parity](bench/results/pair.json) · [Kafka readback](bench/results/replay.json) · [Drift injection](bench/results/shift.json) · [Short load tests](bench/results/short.jsonl)

## Run a local demo

Use Python 3.11 or 3.12 and Docker Compose v2. LightGBM on macOS also needs libomp. Ports 19092 and 16380 must be free.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,stream]'
docker compose up -d --wait redis redpanda
pytest -q -m 'not data'
bash scripts/integration.sh
```

The script trains on 12,000 generated rows, replays without labels, restarts after 5,000 events, then verifies both scores and flags. The synthetic run only tests the pipeline. All reported fraud metrics above use the verified real dataset.

## Reproduce the full result

```sh
python scripts/download_data.py
pytest -q
python -m training.pair
python -m training.registry register
python -m services.live --topic audit1 --limit 10000 --workers 2
```

Wait for Ready, then run this in another activated terminal. Leave the producer running while the first scorer exits.

```sh
python -m services.replay data/raw/creditcard.csv --broker 127.0.0.1:19092 --topic audit1 --rate 4000
```

Resume in the first terminal and audit once both processes finish.

```sh
python -m services.live --topic audit1 --limit 284807 --workers 2
python -m services.audit --topic audit1
```

Use a fresh topic for each new input file or model pair. For the original tuning experiment see training.train and notebooks/01_eda.ipynb. The pair command fits two fixed configurations, checks every test row against LightGBM with float32 inputs and exports the feature list, threshold, model digest and training deciles. The default scorer reads local artifacts. Add --registry to both scorer invocations to use MLflow aliases. The local store defaults to SQLite. Running `python -m training.registry promote` swaps champion and challenger and records the previous champion. Restart on a new topic after changing aliases. Never run promotions concurrently.

## Ordering, failure and recovery

- One process owns one partition. The dataset has no account ID, so all histories are global. Two workers parallelize model calls within an ordered batch. Do not start concurrent owners for the same topic.
- Features include V1–V28, log amount, event hour, the last 60 seconds of traffic, previous event gap, and amount mean, standard deviation and z-score over the current and preceding 59 ten-second buckets. Integer cent totals survive JSON checkpointing. Tests use a brute-force reference.
- The producer accepts constant rate or --speedup and excludes labels. Unexpected fields, invalid values, backwards time and sequence gaps fail the run.
- The scorer waits for Kafka acknowledgements, saves its feature window and next offset to Redis, then commits input offsets. A Redis outage during scoring leaves state in memory and pauses commits. A missing or stale checkpoint behind committed offsets stops recovery. Delivery is at least once. A crash before checkpointing can duplicate output, so consumers must deduplicate by topic and transaction ID. The strict audit flags duplicates.
- The full replay measured 13.19 ms median and 2,289 ms p99 from producer timestamp to scoring, including downtime. This excludes output acknowledgement. All measurements used a single local host and a single broker replica.

## Load, drift and monitoring

```sh
python -m services.benchmark --warmup 2 --seconds 6 --repeat 1
docker compose --profile monitor up -d
python -m services.live --registry --topic shift1 --metrics-host 0.0.0.0
```

In another terminal run the following. Only expose metrics on a trusted network. The default bind address is loopback.

```sh
python -m services.replay data/raw/creditcard.csv --broker 127.0.0.1:19092 --topic shift1 --rate 1000 --drift-after 10000
```

[Grafana](http://localhost:13000) provisions the StreamGuard dashboard. [Prometheus](http://localhost:19090) checks input shift, scorer availability and Redis fallback. The scorer compares the latest 10,000 events with training deciles every 15 seconds during traffic. The input alert requires maximum PSI above 0.2 for two minutes with ongoing traffic. Window and clock features are excluded from the maximum. Natural time variation can also trip this diagnostic. PSI does not measure fraud accuracy.

In a separate 20,000-row test, tripling amounts and shifting V14 and V17 by 1.5 training standard deviations after 10,000 rows produced final PSI of 0.509, 3.384 and 4.076 for log amount, V14 and V17. The short injection tested detection, not the two-minute alert timer.

| Offered events/s | One worker p50 / p99 ms | Two workers p50 / p99 ms |
|---:|---:|---:|
| 500 | 8.72 / 17.97 | 7.98 / 22.43 |
| 1,000 | 8.83 / 17.07 | 9.79 / 92.76 |
| 2,000 | 8.83 / 77.01 | 8.81 / 37.77 |
| 4,000 | 10.73 / 23.95 | 10.82 / 24.09 |

One short run per setting, six measured seconds after two seconds of warmup. These are smoke tests, not sustained capacity estimates. The benchmark defaults to three repeats with 10 seconds of warmup and 60 measured seconds. It creates fresh topics and requires a new output path on each run. Use a disposable broker. Run `docker compose --profile monitor down` to stop the stack. Keep raw data, MLflow artifacts and transaction-level output out of Git.
