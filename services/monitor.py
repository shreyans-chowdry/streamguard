"""Bounded rolling drift diagnostics and operational measurements."""

from collections import deque

import numpy as np
from prometheus_client import Counter, Gauge, Histogram

EVENTS = Counter("events", "Acknowledged decisions")
FRAUD = Counter("decisions_fraud", "Positive champion decisions")
BATCH = Histogram(
    "batch_size", "Events per inference call", buckets=(1, 5, 10, 25, 50, 100, 250, 500)
)
STAGE = Histogram("stage_seconds", "Wall time per batch", ["stage"])
LATENCY = Histogram(
    "end_to_end_latency_seconds",
    "Producer send to decision, before delivery",
    buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60),
)
FALLBACK = Gauge("feature_fallback", "Local state pending Redis recovery")
PSI = Gauge("drift_psi", "Population stability index", ["feature"])
MAX = Gauge("drift_psi_max", "Max PSI over monitored model inputs")
DISAGREE = Counter("shadow_disagreement", "Different binary predictions")


class Drift:
    def __init__(self, ref, size=10000):
        self.ref = ref
        self.rows = deque(maxlen=size)

    def measure(self):
        from common.features import FEATURE_NAMES

        if len(self.rows) < self.rows.maxlen:
            return {}
        x = np.asarray(self.rows)
        out = {}
        for i, name in enumerate(FEATURE_NAMES):
            spec = self.ref[name]
            expected = np.asarray(spec["freq"])
            obs = np.bincount(
                np.searchsorted(spec["edges"], x[:, i]), minlength=len(expected)
            ) / len(x)
            out[name] = float(np.sum((obs - expected) * np.log((obs + 1e-6) / (expected + 1e-6))))
            PSI.labels(name).set(out[name])
        # Global count and clock features are deliberately seasonal in a 48 h dataset.
        MAX.set(max(out[n] for n in FEATURE_NAMES[:29]))
        return out
