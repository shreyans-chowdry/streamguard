"""M1: train the fraud model and log every run to MLflow.

    python -m training.train            # grid + baseline, writes bench/results/m1_metrics.json

LightGBM with scale_pos_weight and early stopping on validation average
precision, over a small grid. A logistic-regression baseline on the same
features shows what the trees add. The best grid point by validation PR-AUC is
retrained-free (early-stopped model kept), its threshold set on validation,
and the test split is scored exactly once.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from training.data import load
from training.evaluate import report, threshold_at_precision

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "bench" / "results"
EXPERIMENT = "streamguard-m1"
SEED = 7

GRID = {
    "num_leaves": [15, 31, 63],
    "min_child_samples": [50, 200],
    "pos_weight": ["sqrt", "none"],  # sqrt(neg/pos) or 1
}


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")


def fit_lgbm(train, valid, num_leaves, min_child_samples, pos_weight):
    ratio = (train.y == 0).sum() / train.y.sum()
    params = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": num_leaves,
        "min_child_samples": min_child_samples,
        # With ~400 positives a leaf can hold one or two frauds; its tiny hessian then
        # gives a huge leaf value and validation AP collapses after a few trees.
        # A hessian floor and L2 keep leaf values bounded.
        "min_sum_hessian_in_leaf": 1.0,
        "lambda_l2": 1.0,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "scale_pos_weight": float(np.sqrt(ratio)) if pos_weight == "sqrt" else 1.0,
        "metric": "average_precision",
        "seed": SEED,
        "deterministic": True,
        "num_threads": os.cpu_count() or 4,
        "verbose": -1,
    }
    booster = lgb.train(
        params,
        lgb.Dataset(train.X, train.y),
        num_boost_round=2000,
        valid_sets=[lgb.Dataset(valid.X, valid.y)],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    return booster, params


def main() -> None:
    import mlflow
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", type=float, default=0.90)
    args = ap.parse_args()

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    train, valid, test = load()
    print(f"train {len(train.y)} ({train.y.sum()} fraud)  valid {len(valid.y)} "
          f"({valid.y.sum()})  test {len(test.y)} ({test.y.sum()})")

    results = {}

    # Baseline: the same features through a scaled logistic regression.
    with mlflow.start_run(run_name="logreg-baseline"):
        t0 = time.time()
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        lr.fit(train.X, train.y)
        pv, pt = lr.predict_proba(valid.X)[:, 1], lr.predict_proba(test.X)[:, 1]
        thr = threshold_at_precision(valid.y, pv, args.precision)
        val, tst = report(valid.y, pv, thr), report(test.y, pt, thr)
        mlflow.log_params({"model": "logreg", "C": 1.0})
        mlflow.log_metrics({f"valid_{k}": v for k, v in val.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in tst.items()})
        results["logreg"] = {"valid": val, "test": tst, "fit_s": round(time.time() - t0, 1)}
        print(f"logreg  valid PR-AUC {val['pr_auc']:.4f}  test PR-AUC {tst['pr_auc']:.4f}")

    # LightGBM grid, selected on validation PR-AUC only.
    best = None
    for nl, mcs, pw in itertools.product(*GRID.values()):
        name = f"lgbm-l{nl}-m{mcs}-w{pw}"
        with mlflow.start_run(run_name=name) as run:
            t0 = time.time()
            booster, params = fit_lgbm(train, valid, nl, mcs, pw)
            pv = booster.predict(valid.X, num_iteration=booster.best_iteration)
            ap_valid = report(valid.y, pv, 0.5)["pr_auc"]
            mlflow.log_params({**params, "best_iteration": booster.best_iteration})
            mlflow.log_metric("valid_pr_auc", ap_valid)
            print(f"{name:<22} valid PR-AUC {ap_valid:.4f}  trees {booster.best_iteration:>4}"
                  f"  {time.time() - t0:.1f}s")
            if best is None or ap_valid > best[0]:
                best = (ap_valid, name, booster, run.info.run_id)

    _, name, booster, run_id = best
    pv = booster.predict(valid.X, num_iteration=booster.best_iteration)
    pt = booster.predict(test.X, num_iteration=booster.best_iteration)
    thr = threshold_at_precision(valid.y, pv, args.precision)
    val, tst = report(valid.y, pv, thr), report(test.y, pt, thr)
    ARTIFACTS.mkdir(exist_ok=True)
    model_path = ARTIFACTS / "lgbm.txt"
    booster.save_model(str(model_path), num_iteration=booster.best_iteration)
    importance = dict(sorted(
        zip(booster.feature_name(), booster.feature_importance("gain").round(1).tolist(),
            strict=True),
        key=lambda kv: -kv[1])[:10])
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in tst.items()})
        mlflow.log_metric("threshold", thr)
        mlflow.set_tag("selected", "true")
        mlflow.log_artifact(str(model_path))
    results["lgbm"] = {"name": name, "best_iteration": booster.best_iteration,
                       "valid": val, "test": tst, "top_gain": importance}
    results["target_precision"] = args.precision

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "m1_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"selected {name}: test PR-AUC {tst['pr_auc']:.4f}  ROC-AUC {tst['roc_auc']:.4f}  "
          f"precision {tst['precision']:.3f}  recall {tst['recall']:.3f}  "
          f"(TP {tst['tp']} FP {tst['fp']} FN {tst['fn']})")


if __name__ == "__main__":
    main()
