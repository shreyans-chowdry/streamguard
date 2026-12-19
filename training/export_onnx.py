"""M2: export the M1 LightGBM model to ONNX, check parity, register it in MLflow.

    python -m training.export_onnx

Writes artifacts/model.onnx and artifacts/model.json (threshold, feature order,
versions), checks ONNX Runtime against LightGBM on 10,000 test rows, then
registers the ONNX file as model "streamguard-fraud" and points the alias
`champion` at the new version. The scorer loads by alias, so promoting a model
never needs a code change.
"""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import onnx
import onnxmltools
import onnxruntime as ort
from onnxmltools.convert.common.data_types import FloatTensorType

from common.features import FEATURE_NAMES
from training.data import load
from training.train import ARTIFACTS, RESULTS, tracking_uri

MODEL_NAME = "streamguard-fraud"
PARITY_ROWS = 10_000
PARITY_TOL = 1e-5


def convert(booster: lgb.Booster) -> onnx.ModelProto:
    # zipmap=False: output plain [N, 2] probabilities instead of a list of dicts.
    return onnxmltools.convert_lightgbm(
        booster,
        initial_types=[("features", FloatTensorType([None, len(FEATURE_NAMES)]))],
        zipmap=False,
        target_opset=15,
    )


def onnx_scores(session: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    # Ask only for the probabilities: the converter declares the label output as shape
    # [1], so fetching it for a batch makes ONNX Runtime print a shape warning.
    probs_name = session.get_outputs()[1].name
    return session.run([probs_name], {"features": X.astype(np.float32)})[0][:, 1]


def main() -> None:
    import mlflow
    from mlflow.tracking import MlflowClient
    booster = lgb.Booster(model_file=str(ARTIFACTS / "lgbm.txt"))
    assert booster.feature_name() == FEATURE_NAMES, "feature order changed since training"
    m1 = json.loads((RESULTS / "m1_metrics.json").read_text())

    model = convert(booster)
    onnx.checker.check_model(model)
    onnx_path = ARTIFACTS / "model.onnx"
    onnx_path.write_bytes(model.SerializeToString())

    _, _, test = load()
    X = test.X.to_numpy()[:PARITY_ROWS]
    # LightGBM sees float32-rounded inputs too, so the comparison isolates the converter.
    ref = booster.predict(X.astype(np.float32).astype(np.float64))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = onnx_scores(sess, X)
    max_diff = float(np.abs(ref - got).max())
    # Rows on the wrong side of the threshold because of the float32 path.
    thr = m1["lgbm"]["test"]["threshold"]
    flips = int(((ref >= thr) != (got >= thr)).sum())

    one = X[:1].astype(np.float32)
    for _ in range(50):
        onnx_scores(sess, one)
    t0 = time.perf_counter()
    n = 2000
    for _ in range(n):
        onnx_scores(sess, one)
    single_us = (time.perf_counter() - t0) / n * 1e6

    print(f"parity on {len(X)} rows: max |diff| = {max_diff:.2e}, decision flips = {flips}")
    print(f"single-row ONNX Runtime latency: {single_us:.0f} us")
    if max_diff > PARITY_TOL:
        raise SystemExit(f"parity failed: {max_diff:.2e} > {PARITY_TOL}")

    meta = {
        "model_name": MODEL_NAME,
        "features": FEATURE_NAMES,
        "threshold": thr,
        "source_run": m1["lgbm"]["name"],
        "onnx_opset": 15,
        "parity_max_abs_diff": max_diff,
        "parity_rows": len(X),
        "parity_flips": flips,
        "single_row_latency_us": round(single_us, 1),
    }
    (ARTIFACTS / "model.json").write_text(json.dumps(meta, indent=2) + "\n")

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("streamguard-m2")
    with mlflow.start_run(run_name="onnx-export") as run:
        mlflow.log_metrics({"parity_max_abs_diff": max_diff, "parity_flips": flips,
                            "single_row_latency_us": single_us, "threshold": thr})
        mlflow.log_artifact(str(onnx_path), artifact_path="model")
        mlflow.log_artifact(str(ARTIFACTS / "model.json"), artifact_path="model")
        uri = f"runs:/{run.info.run_id}/model"
    client = MlflowClient()
    try:
        client.create_registered_model(MODEL_NAME)
    except mlflow.exceptions.MlflowException:
        pass  # already registered
    version = client.create_model_version(MODEL_NAME, uri, run.info.run_id)
    client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
    meta["registry_version"] = int(version.version)
    (RESULTS / "m2_export.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"registered {MODEL_NAME} v{version.version} as @champion")


if __name__ == "__main__":
    main()
