"""Read back decisions from Kafka, check order, score parity and held-out performance."""

import argparse
import json
import time
import uuid
from pathlib import Path

import numpy as np
from confluent_kafka import Consumer, TopicPartition
from sklearn.metrics import average_precision_score

from common.schema import Decision
from services.model import Scorer
from training.data import DATA, load
from training.evaluate import report


def paired_interval(y, a, b, repeats=200):
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(y == k) for k in (0, 1)]
    differences = []
    for _ in range(repeats):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        differences.append(
            average_precision_score(y[idx], b[idx]) - average_precision_score(y[idx], a[idx])
        )
    return np.quantile(differences, [0.025, 0.975]).tolist()


def readback(broker, topic, n):
    c = Consumer(
        {
            "bootstrap.servers": broker,
            "group.id": str(uuid.uuid4()),
            "enable.auto.commit": False,
            "auto.offset.reset": "error",
        }
    )
    part = TopicPartition(topic + ".decisions", 0, 0)
    scores = np.empty((2, n))
    flags = np.empty((2, n), bool)
    times = np.empty((2, n), np.int64)
    try:
        if c.get_watermark_offsets(part, timeout=15) != (0, n):
            raise ValueError("Expected a fresh, complete decision topic")
        c.assign([part])
        i = 0
        last = time.monotonic()
        while i < n:
            for msg in c.consume(2000, timeout=0.5):
                if msg.error():
                    raise RuntimeError(msg.error())
                d = Decision.model_validate_json(msg.value())
                if d.txn_id != i or msg.key() != str(i).encode() or d.shadow_is_fraud is None:
                    raise ValueError(f"Incomplete or unordered decision at {i}")
                scores[:, i] = d.score, d.shadow_score
                flags[:, i] = d.is_fraud, d.shadow_is_fraud
                times[:, i] = d.producer_send_ts, d.decided_ts
                i += 1
                last = time.monotonic()
            if time.monotonic() - last > 15:
                raise TimeoutError("Decision topic stalled")
        return scores, flags, times
    finally:
        c.close()


def audit(args):
    train, valid, test = load(args.csv)
    n = sum(len(s.y) for s in (train, valid, test))
    scores, flags, times = readback(args.broker, args.topic, n)
    x = np.concatenate([s.X.to_numpy(dtype=np.float32) for s in (train, valid, test)])
    result = {
        "rows": n,
        "send_to_score_ms_p50_p99": np.percentile((times[1] - times[0]) / 1e6, [50, 99]).tolist(),
    }
    for i, name in enumerate(["champion", "challenger"]):
        model = Scorer.from_dir(args.root / name)
        expected = model.score(x)
        diff = float(np.max(abs(scores[i] - expected)))
        flips = int(np.count_nonzero(flags[i] != (expected.astype(float) >= model.threshold)))
        if not np.isfinite(diff) or diff > 1e-5 or flips:
            raise ValueError(f"{name}: {diff=}, {flips=}")
        result[name] = dict(
            max_abs_error=diff,
            flips=flips,
            test=report(test.y, scores[i, -len(test.y) :], model.threshold),
        )
    result["test_ap_delta_95pct"] = paired_interval(test.y, *scores[:, -len(test.y) :])
    result["test_disagreements"] = int(np.sum(flags[0, -len(test.y) :] != flags[1, -len(test.y) :]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--broker", default="127.0.0.1:19092")
    parser.add_argument("--topic", default="transactions")
    parser.add_argument("--csv", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=Path("artifacts/pair"))
    print(json.dumps(audit(parser.parse_args()), indent=2))
