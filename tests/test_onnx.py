"""ONNX export parity on a small synthetic model (no dataset needed)."""

import lightgbm as lgb
import numpy as np
import onnxruntime as ort

from common.features import FEATURE_NAMES
from training.export_onnx import convert, onnx_scores


def test_onnx_matches_lightgbm():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, len(FEATURE_NAMES)))
    y = (X[:, 0] + 0.5 * X[:, 3] * X[:, 7] + rng.normal(scale=0.5, size=3000) > 1.5).astype(int)
    booster = lgb.train(
        {"objective": "binary", "num_leaves": 15, "verbose": -1, "seed": 0},
        lgb.Dataset(X, y, feature_name=FEATURE_NAMES),
        num_boost_round=50,
    )
    sess = ort.InferenceSession(convert(booster).SerializeToString(),
                                providers=["CPUExecutionProvider"])
    X32 = X.astype(np.float32)
    ref = booster.predict(X32.astype(np.float64))
    assert np.abs(ref - onnx_scores(sess, X32)).max() < 1e-5
