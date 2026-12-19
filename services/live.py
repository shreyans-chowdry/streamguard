"""Single ordered stream with durable recovery and paired ONNX decisions."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import redis
from confluent_kafka import Consumer, Producer, TopicPartition

from common.features import FeatureState
from common.schema import Decision, Transaction
from services import monitor as m
from services.model import Scorer
from services.replay import publish


class Engine:
    def __init__(self, models, checkpoint=None, pool=None):
        self.models = models
        self.pool = pool
        self.versions = [s.version for s in models]
        self.state = FeatureState()
        self.next_id = 0
        self.previous = -1
        if checkpoint:
            if checkpoint["versions"] != self.versions:
                raise ValueError("Start a new topic after model changes")
            self.state = FeatureState.restore(checkpoint["state"])
            self.next_id = checkpoint["next_id"]
            self.previous = checkpoint["previous"]

    def checkpoint(self, offset):
        return json.dumps(
            dict(
                state=self.state.snapshot(),
                versions=self.versions,
                next_id=self.next_id,
                previous=self.previous,
                offset=offset,
            )
        )

    def score(self, items):
        rows = []
        with m.STAGE.labels("features").time():
            for t in items:
                if t.txn_id != self.next_id or t.event_time < self.previous:
                    raise ValueError(f"Expected ordered transaction {self.next_id}")
                rows.append(self.state.update(t.event_time, t.amount, t.v))
                self.next_id += 1
                self.previous = t.event_time
        x = np.asarray(rows, dtype=np.float32)
        m.BATCH.observe(len(x))
        with m.STAGE.labels("inference").time():

            def predict(model):
                return model.score(x)

            scores = list((self.pool.map if self.pool else map)(predict, self.models))
        if not np.isfinite(scores).all() or np.min(scores) < 0 or np.max(scores) > 1:
            raise ValueError("Invalid probability")
        a, b = self.models
        now = time.time_ns()
        decisions = [
            Decision(
                txn_id=t.txn_id,
                score=p,
                is_fraud=float(p) >= a.threshold,
                model_version=a.version,
                shadow_score=q,
                shadow_is_fraud=float(q) >= b.threshold,
                shadow_model_version=b.version,
                producer_send_ts=t.producer_send_ts,
                decided_ts=now,
            )
            for t, p, q in zip(items, *scores, strict=True)
        ]
        return x, decisions


def run(args):
    from confluent_kafka import KafkaError, KafkaException
    from confluent_kafka.admin import AdminClient, NewTopic
    from prometheus_client import start_http_server

    conf = {"bootstrap.servers": args.broker}
    admin = AdminClient(conf)
    output = args.topic + ".decisions"
    for name in (args.topic, output):
        try:
            admin.create_topics(
                [NewTopic(name, num_partitions=1, replication_factor=1)], request_timeout=15
            )[name].result()
        except KafkaException as e:
            if e.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise
        if len(admin.list_topics(name, timeout=10).topics[name].partitions) != 1:
            raise ValueError("Global features require exactly one partition")
    aliases = ["champion", "challenger"]
    if args.registry:
        import mlflow
        from mlflow.tracking import MlflowClient

        from training.train import tracking_uri

        mlflow.set_tracking_uri(tracking_uri())
        models = [Scorer.from_registry(a) for a in aliases]
        mv = MlflowClient().get_model_version_by_alias("streamguard-fraud", "champion")
        ref = Path(mlflow.artifacts.download_artifacts(mv.source))
    else:
        models = [Scorer.from_dir(args.root / a) for a in aliases]
        ref = args.root / "champion"
    drift = m.Drift(json.loads((ref / "reference.json").read_text()))
    store = redis.Redis.from_url(args.redis, socket_timeout=1, socket_connect_timeout=1)
    key = "streamguard:" + args.topic
    saved = json.loads(store.get(key) or "null")
    pool = ThreadPoolExecutor(2) if args.workers == 2 else None
    engine = Engine(models, saved, pool)
    consumer = Consumer(
        {
            **conf,
            "group.id": key,
            "enable.auto.commit": False,
            "fetch.wait.max.ms": 10,
            "auto.offset.reset": "error",
        }
    )
    producer = Producer({**conf, "enable.idempotence": True, "linger.ms": 1})
    part = TopicPartition(args.topic, 0)
    try:
        offset = saved["offset"] if saved else 0
        low, high = consumer.get_watermark_offsets(part, timeout=15)
        committed = consumer.committed([part], timeout=15)[0].offset
        if not low <= offset <= high or committed > offset:
            raise RuntimeError("Missing or stale checkpoint, replay on a fresh topic")
        consumer.assign([TopicPartition(args.topic, 0, offset)])
        start_http_server(args.metrics_port, addr=args.metrics_host)
        print("Ready", engine.next_id, flush=True)
        last = time.monotonic()
        measured = last
        while args.limit is None or engine.next_id < args.limit:
            size = 500 if args.limit is None else min(500, args.limit - engine.next_id)
            batch = consumer.consume(size, timeout=0.01)
            if not batch:
                if args.idle and time.monotonic() - last > args.idle:
                    raise TimeoutError("No input before idle deadline")
                continue
            last = time.monotonic()
            for msg in batch:
                if msg.error():
                    raise KafkaException(msg.error())
            items = [Transaction.model_validate_json(msg.value()) for msg in batch]
            x, decisions = engine.score(items)
            with m.STAGE.labels("publish").time():
                publish(decisions, producer, output)
            drift.rows.extend(x)
            for d in decisions:
                m.LATENCY.observe((d.decided_ts - d.producer_send_ts) / 1e9)
                m.FRAUD.inc(int(d.is_fraud))
                m.DISAGREE.inc(int(d.is_fraud != d.shadow_is_fraud))
            m.EVENTS.inc(len(batch))
            if last - measured >= 15:
                drift.measure()
                measured = last
            offset = batch[-1].offset() + 1
            with m.STAGE.labels("checkpoint").time():
                try:
                    store.set(key, engine.checkpoint(offset))
                except (redis.ConnectionError, redis.TimeoutError):
                    m.FALLBACK.set(1)
                    continue
                m.FALLBACK.set(0)
                consumer.commit(offsets=[TopicPartition(args.topic, 0, offset)], asynchronous=False)
        if engine.next_id and json.loads(store.get(key) or "{}").get("next_id") != engine.next_id:
            raise RuntimeError("Redis checkpoint incomplete")
        print(json.dumps(dict(processed=engine.next_id, psi=drift.measure())))
    finally:
        consumer.close()
        if pool:
            pool.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("artifacts/pair"))
    p.add_argument("--registry", action="store_true")
    p.add_argument("--broker", default="127.0.0.1:19092")
    p.add_argument("--topic", default="transactions")
    p.add_argument("--redis", default="redis://localhost:16380")
    p.add_argument("--metrics-host", default="127.0.0.1")
    p.add_argument("--metrics-port", type=int, default=18001)
    p.add_argument("--workers", type=int, choices=[1, 2], default=1)
    p.add_argument("--idle", type=float, default=0)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
