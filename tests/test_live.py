import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from common.features import FEATURE_NAMES, build_features
from common.schema import Transaction
from services.audit import paired_interval
from services.live import Engine
from services.monitor import Drift
from services.replay import shifted
from training.pair import reference


class Model:
    threshold = 0.5
    version = "test"

    def score(self, x):
        return np.full(len(x), 0.5)


def event(i, t):
    return Transaction(txn_id=i, event_time=t, amount=i + 1, v=[0.0] * 28, producer_send_ts=1)


def test_checkpoint_and_offline_agree():
    items = [event(i, t) for i, t in enumerate([0, 0, 59, 60, 61, 599, 600, 601, 1600])]
    df = pd.DataFrame(
        [
            dict.fromkeys(FEATURE_NAMES[:28], 0.0) | {"Time": e.event_time, "Amount": e.amount}
            for e in items
        ]
    )
    models = [Model(), Model()]
    engine = Engine(models)
    x, _ = engine.score(items[:4])
    recovered = Engine(models, json.loads(engine.checkpoint(4)))
    y, ds = recovered.score(items[4:])
    np.testing.assert_array_equal(np.vstack([x, y]), build_features(df).to_numpy(np.float32))
    assert all(d.is_fraud and d.shadow_is_fraud for d in ds)
    with pytest.raises(ValueError, match="ordered"):
        recovered.score(items[:1])


@pytest.mark.parametrize("change", [{"Class": 0}, {"amount": -1}, {"v": [np.nan] * 28}, {"v": []}])
def test_reject_bad_or_labelled(change):
    with pytest.raises(ValidationError):
        Transaction.model_validate(event(0, 0).model_dump() | change)


def test_drift():
    x = pd.DataFrame(np.random.default_rng(3).normal(size=(1000, 35)), columns=FEATURE_NAMES)
    ref = reference(x)
    monitor = Drift(ref, size=len(x))
    assert not monitor.measure()
    monitor.rows.extend(x.to_numpy())
    assert max(monitor.measure().values()) == 0
    stream = list(shifted([event(0, 0), event(1, 1)], 1, ref))
    assert stream[0].amount == 1 and stream[1].amount == 6
    assert stream[1].v[13] > 0 and stream[1].v[16] > 0
    x["V14"] += stream[1].v[13]
    monitor.rows.extend(x.to_numpy())
    assert monitor.measure()["V14"] > 0.2


def test_paired_interval():
    y = np.array([0, 1] * 10)
    assert paired_interval(y, y, y, 10) == [0, 0]
