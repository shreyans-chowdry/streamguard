"""Load the scoring model for the services: by MLflow alias, or from local artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from common.features import FEATURE_NAMES

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


@dataclass
class Scorer:
    session: ort.InferenceSession
    threshold: float
    version: str

    @classmethod
    def from_dir(cls, path: Path = ARTIFACTS, version: str = "local") -> Scorer:
        meta = json.loads((path / "model.json").read_text())
        if meta["features"] != FEATURE_NAMES:
            raise ValueError("model was trained on a different feature list")
        blob = (path / "model.onnx").read_bytes()
        if "version" in meta and hashlib.sha256(blob).hexdigest()[:16] != meta["version"]:
            raise ValueError("ONNX model does not match metadata")
        if not 0 <= float(meta["threshold"]) <= 1:
            raise ValueError("Invalid threshold")
        sess = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
        return cls(
            sess,
            float(meta["threshold"]),
            meta.get("version", version) if version == "local" else version,
        )

    @classmethod
    def from_registry(cls, alias: str = "champion", name: str = "streamguard-fraud") -> Scorer:
        import mlflow
        from mlflow.tracking import MlflowClient

        mv = MlflowClient().get_model_version_by_alias(name, alias)
        local = Path(mlflow.artifacts.download_artifacts(mv.source))
        return cls.from_dir(local, version=f"{name}/v{mv.version}")

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        probs_name = self.session.get_outputs()[1].name
        return self.session.run([probs_name], {"features": X})[0][:, 1]
