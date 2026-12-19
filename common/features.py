"""The single feature definition shared by training (offline) and the scorer (online).

The dataset has no card or customer id, so the stream features are global:
they describe the traffic around a transaction, not one account's history.

Features for a transaction at event time t (seconds since the first transaction):
  V1..V28            raw PCA components
  log_amount         log1p(Amount)
  hour_of_day        floor(t / 3600) mod 24
  txn_count_60s      transactions seen so far with time in (t - 60, t], this one included
  amount_mean_600s   mean Amount over the last 60 ten-second buckets (this bucket included)
  amount_std_600s    population std over the same buckets
  amount_z_600s      (Amount - mean) / std, 0 when std is 0
  secs_since_prev    t minus the previous transaction's time (-1 for the first one)

Amounts are summed as integer cents (every Amount in the dataset has at most 2
decimals), so window sums and sums of squares are exact: no rounding drift as
buckets leave the window, an exactly zero std when all amounts are equal, and
lossless JSON checkpoints in Redis.

Windows depend on arrival order for transactions with equal timestamps:
a transaction counts the ones that arrived before it, never later ones, which
is all a streaming system can know. The 600 s window uses 10 s buckets so the
Redis implementation (M4) can keep one running sum per bucket and match exactly.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pandas as pd

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
STREAM_FEATURES = [
    "log_amount",
    "hour_of_day",
    "txn_count_60s",
    "amount_mean_600s",
    "amount_std_600s",
    "amount_z_600s",
    "secs_since_prev",
]
FEATURE_NAMES = V_COLUMNS + STREAM_FEATURES

COUNT_WINDOW_S = 60.0
BUCKET_S = 10.0
AMOUNT_BUCKETS = 60  # 60 x 10 s = 600 s


def bucket_of(t: float) -> int:
    """Index of the 10-second bucket that contains event time t."""
    return math.floor(t / BUCKET_S)


def to_cents(amount: float) -> int:
    """Amount as integer cents."""
    return round(amount * 100)


class FeatureState:
    """Streaming feature state: O(1) amortised work per transaction (two deques)."""

    def __init__(self) -> None:
        self._times: deque[float] = deque()  # event times in the 60 s count window
        self._buckets: deque[list[int]] = deque()  # [bucket, count, cents, cents_sq]
        self._n = 0
        self._sum = 0  # integer cents
        self._sum_sq = 0
        self._prev_time: float | None = None

    def snapshot(self):
        return dict(
            times=list(self._times),
            buckets=list(map(list, self._buckets)),
            previous=self._prev_time,
        )

    @classmethod
    def restore(cls, data):
        state = cls()
        state._times = deque(data["times"])
        state._prev_time = data["previous"]
        state._buckets = deque(map(list, data["buckets"]))
        for _, count, cents, squared in state._buckets:
            state._n += count
            state._sum += cents
            state._sum_sq += squared
        return state

    def update(self, t: float, amount: float, v: np.ndarray | list[float]) -> np.ndarray:
        """Add one transaction (in arrival order) and return its feature vector."""
        stream = self.update_stream(t, amount)
        return np.concatenate([np.asarray(v, dtype=np.float64), stream])

    def update_stream(self, t: float, amount: float) -> np.ndarray:
        """Add one transaction and return only the 7 stream features (in STREAM_FEATURES order)."""
        # 60 s count window: (t - 60, t]
        self._times.append(t)
        while self._times[0] <= t - COUNT_WINDOW_S:
            self._times.popleft()
        count_60 = len(self._times)

        # 600 s amount window in 10 s buckets: buckets [b - 59, b]
        c = to_cents(amount)
        b = bucket_of(t)
        if self._buckets and self._buckets[-1][0] == b:
            entry = self._buckets[-1]
        else:
            entry = [b, 0, 0, 0]
            self._buckets.append(entry)
        entry[1] += 1
        entry[2] += c
        entry[3] += c * c
        self._n += 1
        self._sum += c
        self._sum_sq += c * c
        while self._buckets[0][0] <= b - AMOUNT_BUCKETS:
            old = self._buckets.popleft()
            self._n -= old[1]
            self._sum -= old[2]
            self._sum_sq -= old[3]
        mean, std = window_stats(self._n, self._sum, self._sum_sq)
        z = (c / 100 - mean) / std if std > 0 else 0.0

        since = -1.0 if self._prev_time is None else t - self._prev_time
        self._prev_time = t
        hour = float(math.floor(t / 3600.0) % 24)
        return np.array([math.log1p(amount), hour, count_60, mean, std, z, since])


def window_stats(n: int, cents: int, cents_sq: int) -> tuple[float, float]:
    """Mean and population std (in currency units) from exact integer cent sums.

    n * sum_sq - sum^2 is computed in exact integer arithmetic, so the variance
    is never negative and is exactly 0 when every amount is equal.
    """
    mean = cents / n / 100
    std = math.sqrt(n * cents_sq - cents * cents) / n / 100
    return mean, std


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute FEATURE_NAMES for a whole dataframe, processing rows in Time order.

    Rows are taken in a stable sort by Time (ties keep file order), which is
    the order the producer replays them in. Returns a frame aligned with df's index.
    """
    order = df.sort_values("Time", kind="stable").index
    state = FeatureState()
    times = df.loc[order, "Time"].to_numpy(dtype=np.float64)
    amounts = df.loc[order, "Amount"].to_numpy(dtype=np.float64)
    stream = np.empty((len(order), len(STREAM_FEATURES)))
    for i, (t, a) in enumerate(zip(times, amounts, strict=True)):
        stream[i] = state.update_stream(t, a)
    out = pd.DataFrame(stream, index=order, columns=STREAM_FEATURES)
    out = pd.concat([df.loc[order, V_COLUMNS].astype(np.float64), out], axis=1)
    return out.loc[df.index, FEATURE_NAMES]
