"""Version both models and manage MLflow aliases without changing live decisions implicitly."""

import argparse
import json
from pathlib import Path

from training.train import tracking_uri

NAME = "streamguard-fraud"


def register(root):
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("streamguard-pair")
    client = MlflowClient()
    if not any(m.name == NAME for m in client.search_registered_models()):
        client.create_registered_model(NAME)
    metrics = json.loads((root / "metrics.json").read_text())
    versions = {}
    for alias in ("champion", "challenger"):
        with mlflow.start_run(run_name=alias) as run:
            mlflow.log_artifacts(str(root / alias), artifact_path="model")
            mlflow.log_metrics(metrics[alias]["test"])
            mv = client.create_model_version(
                NAME, mlflow.get_artifact_uri("model"), run.info.run_id
            )
            versions[alias] = mv.version
    for alias, version in versions.items():
        client.set_registered_model_alias(NAME, alias, version)
    return versions


def promote():
    from mlflow.tracking import MlflowClient

    from services.model import Scorer

    client = MlflowClient(tracking_uri=tracking_uri())
    before = client.get_model_version_by_alias(NAME, "champion")
    after = client.get_model_version_by_alias(NAME, "challenger")
    if before.version == after.version:
        raise ValueError("Aliases already point at the same model")
    Scorer.from_registry("challenger")
    client.set_registered_model_alias(NAME, "previous", before.version)
    client.set_registered_model_alias(NAME, "champion", after.version)
    client.set_registered_model_alias(NAME, "challenger", before.version)
    return after.version


if __name__ == "__main__":
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["register", "promote"])
    p.add_argument("--root", type=Path, default=Path("artifacts/pair"))
    args = p.parse_args()
    print(register(args.root) if args.action == "register" else promote())
