"""Replay the original time-sorted creditcard.csv without transmitting fraud labels."""

import argparse
import csv
import json
import math
import time
from itertools import islice
from pathlib import Path

from common.schema import Transaction


def events(rows, rate=None, speedup=None, clock=time.monotonic, sleep=time.sleep):
    if (rate is None) == (speedup is None):
        raise ValueError("Choose exactly one pacing mode")
    factor = rate if rate is not None else speedup
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("Pacing factor must be positive and finite")
    start = clock()
    previous = first = None
    for i, row in enumerate(rows):
        t = float(row["Time"])
        amount = float(row["Amount"])
        features = [float(row[f"V{j}"]) for j in range(1, 29)]
        if not all(map(math.isfinite, [t, amount, *features])) or min(t, amount) < 0:
            raise ValueError(f"Invalid numeric field in transaction {i}")
        if previous is not None and t < previous:
            raise ValueError(f"Out-of-order transaction {i}")
        if first is None:
            first = t
        previous = t
        offset = i / rate if rate is not None else (t - first) / speedup
        delay = start + offset - clock()
        if delay > 0:
            sleep(delay)
        yield Transaction(
            txn_id=i, event_time=t, amount=amount, v=features, producer_send_ts=time.time_ns()
        )


def shifted(stream, after, reference):
    if after < 0:
        raise ValueError("Negative shift position")
    for item in stream:
        if item.txn_id >= after:
            item.amount *= 3
            for j in (14, 17):
                item.v[j - 1] += 1.5 * reference[f"V{j}"]["std"]
        yield item


def publish(stream, producer, topic="transactions"):
    errors = []

    def delivered(error, _message):
        if error is not None:
            errors.append(str(error))

    count = 0
    try:
        for item in stream:
            while True:
                if errors:
                    raise RuntimeError(errors[0])
                try:
                    producer.produce(
                        topic,
                        key=str(item.txn_id),
                        value=item.model_dump_json(),
                        on_delivery=delivered,
                    )
                    break
                except BufferError:
                    producer.poll(0.1)
            producer.poll(0)
            count += 1
    finally:
        remaining = producer.flush(30)
    if remaining or errors:
        raise RuntimeError(f"{remaining} outstanding deliveries, errors: {errors[:3]}")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    pace = parser.add_mutually_exclusive_group(required=True)
    pace.add_argument("--rate", type=float)
    pace.add_argument("--speedup", type=float)
    parser.add_argument("--broker", help="Omit to preview JSON locally")
    parser.add_argument("--topic", default="transactions")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--drift-after", type=int)
    parser.add_argument(
        "--reference", type=Path, default=Path("artifacts/pair/champion/reference.json")
    )
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8-sig") as file:
        stream = events(csv.DictReader(file), args.rate, args.speedup)
        stream = islice(stream, args.limit)
        if args.drift_after is not None:
            stream = shifted(stream, args.drift_after, json.loads(args.reference.read_text()))
        if not args.broker:
            for item in stream:
                print(item.model_dump_json())
            return
        from confluent_kafka import Producer

        producer = Producer(
            {
                "bootstrap.servers": args.broker,
                "acks": "all",
                "enable.idempotence": True,
                "linger.ms": 1,
            }
        )
        print(f"Delivered {publish(stream, producer, args.topic)} transactions")


if __name__ == "__main__":
    main()
