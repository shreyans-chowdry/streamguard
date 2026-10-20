"""M1 tests: streaming features equal a brute-force definition; split is time-ordered."""

import math
import random
import statistics
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from common.features import (
    FEATURE_NAMES,
    STREAM_FEATURES,
    FeatureState,
    bucket_of,
    build_features,
)
from training.split import time_split


def brute_force(events):
    """Recompute every stream feature from scratch for each event (O(n^2), obviously right)."""
    out = []
    for i, (t, a) in enumerate(events):
        seen = events[: i + 1]
        count = sum(1 for (s, _) in seen if t - 60 < s <= t)
        b = bucket_of(t)
        amounts = [Fraction(round(x * 100), 100) for (s, x) in seen if b - 59 <= bucket_of(s) <= b]
        mean = float(statistics.mean(amounts))  # exact rational arithmetic, then one rounding
        std = float(statistics.pstdev(amounts)) if len(amounts) > 1 else 0.0
        z = (float(Fraction(round(a * 100), 100)) - mean) / std if std > 0 else 0.0
        since = -1.0 if i == 0 else t - events[i - 1][0]
        hour = float(math.floor(t / 3600) % 24)
        out.append([math.log1p(a), hour, count, mean, std, z, since])
    return np.array(out)


def random_stream(n, seed):
    rng = random.Random(seed)
    t, events = 0.0, []
    for _ in range(n):
        t += rng.choice([0, 0, 1, 2, 5, 13, 61, 250, 700])  # ties and gaps beyond each window
        events.append((t, round(rng.lognormvariate(3, 1.5), 2)))
    return events


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_stream_features_match_brute_force(seed):
    events = random_stream(400, seed)
    state = FeatureState()
    got = np.array([state.update_stream(t, a) for t, a in events])
    want = brute_force(events)
    np.testing.assert_array_equal(got[:, [0, 1, 2, 6]], want[:, [0, 1, 2, 6]])
    np.testing.assert_allclose(got[:, 3:6], want[:, 3:6], rtol=1e-12, atol=1e-12)


def test_equal_amounts_give_zero_std_and_zero_z():
    state = FeatureState()
    for i in range(20):
        f = state.update_stream(float(i), 42.0)
    assert f[STREAM_FEATURES.index("amount_std_600s")] == 0.0
    assert f[STREAM_FEATURES.index("amount_z_600s")] == 0.0


def test_window_edges():
    state = FeatureState()
    state.update_stream(0.0, 1.0)
    f = state.update_stream(60.0, 1.0)  # (0, 60]: the event at t=0 has left
    assert f[STREAM_FEATURES.index("txn_count_60s")] == 1
    f = state.update_stream(60.0, 1.0)  # same second: counts the earlier arrival
    assert f[STREAM_FEATURES.index("txn_count_60s")] == 2


def make_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 20_000, n)).astype(float)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", times)
    df["Amount"] = rng.exponential(80, n).round(2)
    df["Class"] = (rng.random(n) < 0.05).astype(int)
    return df.sample(frac=1, random_state=seed)  # shuffled: order must not matter


def test_build_features_shape_order_and_alignment():
    df = make_df()
    feats = build_features(df)
    assert list(feats.columns) == FEATURE_NAMES
    assert feats.index.equals(df.index)
    np.testing.assert_array_equal(feats["V3"].to_numpy(), df["V3"].to_numpy())
    # the earliest transaction has no predecessor
    first = df["Time"].idxmin()
    assert feats.loc[first, "secs_since_prev"] == -1.0


def test_time_split_is_ordered_disjoint_and_keeps_ties_together():
    df = make_df(1000, seed=3)
    tr, va, te = time_split(df)
    assert len(tr) + len(va) + len(te) == len(df)
    assert set(tr).isdisjoint(va) and set(va).isdisjoint(te)
    assert df.loc[tr, "Time"].max() < df.loc[va, "Time"].min()
    assert df.loc[va, "Time"].max() < df.loc[te, "Time"].min()
    assert abs(len(tr) / len(df) - 0.70) < 0.02


@pytest.mark.data
def test_real_dataset_split_and_features():
    df = pd.read_csv("data/raw/creditcard.csv")
    tr, va, te = time_split(df)
    assert df.loc[tr, "Time"].max() < df.loc[te, "Time"].min()
    feats = build_features(df.iloc[:5000])
    assert np.isfinite(feats.to_numpy()).all()
    cents = df["Amount"] * 100
    assert np.allclose(cents, cents.round(), atol=1e-6)  # integer cents are exact
