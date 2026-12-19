"""Fit two LightGBM variants on an ordered split. Publish only after parity checks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import pandas as pd

from common.features import FEATURE_NAMES
from services.model import Scorer
from training.data import DATA, load
from training.evaluate import report, threshold_at_precision
from training.export_onnx import convert
from training.train import fit_lgbm


def fixture(path, n=12000):
    rng = np.random.default_rng(42)
    v = rng.normal(size=(n, 28))
    amount = rng.lognormal(3, 1, n).round(2)
    y = ((v[:, 13] < -1.65) & (v[:, 16] < 0.1)) | (v[:, 2] > 2.6)
    frame = pd.DataFrame(v, columns=FEATURE_NAMES[:28])
    frame.insert(0, "Time", np.cumsum(rng.integers(0, 3, n)))
    frame["Amount"] = amount
    frame["Class"] = y.astype(int)
    path.parent.mkdir(exist_ok=True, parents=True)
    frame.to_csv(path, index=False)


def reference(x):
    result = {}
    for name in FEATURE_NAMES:
        col = x[name].to_numpy()
        edges = np.unique(np.quantile(col, np.arange(1, 10) / 10))
        freq = np.bincount(np.searchsorted(edges, col), minlength=len(edges) + 1) / len(col)
        result[name] = dict(edges=edges.tolist(), freq=freq.tolist(), std=float(col.std()))
    return result


def train_pair(path, root):
    train, valid, test = load(path)
    root.mkdir(parents=True, exist_ok=True)
    ref = reference(train.X)
    record = dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        split=[len(part.y) for part in (train, valid, test)],
    )
    for alias, leaves, minimum in [("champion", 31, 200), ("challenger", 15, 50)]:
        model, _ = fit_lgbm(train, valid, leaves, minimum, "none")
        folder = root / alias
        folder.mkdir(exist_ok=True)
        graph = convert(model)
        onnx.checker.check_model(graph)
        blob = graph.SerializeToString()
        (folder / "model.onnx").write_bytes(blob)
        version = hashlib.sha256(blob).hexdigest()[:16]
        threshold = threshold_at_precision(valid.y, model.predict(valid.X))
        meta = dict(features=FEATURE_NAMES, threshold=threshold, version=version)
        (folder / "model.json").write_text(json.dumps(meta))
        (folder / "reference.json").write_text(json.dumps(ref))
        x = test.X.to_numpy(dtype=np.float32)
        expected = model.predict(x.astype(np.float64))
        got = Scorer.from_dir(folder).score(x)
        diff = float(np.max(np.abs(got - expected)))
        flips = int(((expected >= threshold) != (got >= threshold)).sum())
        if not np.isfinite(got).all() or diff > 1e-5 or flips:
            raise ValueError(f"ONNX parity failure: {diff=}, {flips=}")
        record[alias] = dict(
            version=version,
            trees=model.best_iteration,
            max_abs_error=diff,
            flips=flips,
            test=report(test.y, got, threshold),
        )
    (root / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=Path("artifacts/pair"))
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    if args.fixture:
        if args.root == Path("artifacts/pair"):
            args.root = Path("artifacts/demo")
        args.csv = args.root / "synthetic.csv"
        fixture(args.csv)
    print(json.dumps(train_pair(args.csv, args.root), indent=2))
