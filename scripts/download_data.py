"""Download the Kaggle credit-card fraud dataset (mlg-ulb/creditcardfraud) and verify it.

    python scripts/download_data.py

Writes data/raw/creditcard.csv. Uses the Kaggle API when ~/.kaggle/kaggle.json
(or KAGGLE_USERNAME/KAGGLE_KEY) is set; otherwise a public Hugging Face mirror
of the same file. Either way the file must match the pinned SHA-256 and
contain 284,807 rows with 492 frauds, or the script fails.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
ROWS, FRAUDS = 284_807, 492
COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
MIRRORS = ["David-Egea/Creditcard-fraud-detection", "JEFFREY-VERDIERE/Creditcard"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path) -> None:
    """Fail loudly unless the file is exactly the published dataset."""
    import pandas as pd

    digest = sha256(path)
    if digest != SHA256:
        raise SystemExit(f"checksum mismatch for {path}: {digest}")
    df = pd.read_csv(path)
    if list(df.columns) != COLUMNS:
        raise SystemExit(f"unexpected columns: {list(df.columns)}")
    if len(df) != ROWS or int(df["Class"].sum()) != FRAUDS:
        got = f"{len(df)} / {int(df['Class'].sum())}"
        raise SystemExit(f"expected {ROWS} rows / {FRAUDS} frauds, got {got}")
    print(f"verified {path}: {len(df):,} rows, {int(df['Class'].sum())} frauds, sha256 ok")


def from_kaggle(out_dir: Path) -> Path | None:
    has_token = (Path.home() / ".kaggle" / "kaggle.json").exists() or (
        os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    )
    if not has_token or shutil.which("kaggle") is None:
        return None
    cmd = ["kaggle", "datasets", "download", "mlg-ulb/creditcardfraud", "-p", str(out_dir)]
    subprocess.run(cmd, check=True)
    with zipfile.ZipFile(out_dir / "creditcardfraud.zip") as z:
        z.extract("creditcard.csv", out_dir)
    (out_dir / "creditcardfraud.zip").unlink()
    return out_dir / "creditcard.csv"


def from_mirror(out_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    last: Exception | None = None
    for repo in MIRRORS:
        try:
            src = hf_hub_download(repo, "creditcard.csv", repo_type="dataset")
            shutil.copyfile(src, out_dir / "creditcard.csv")
            print(f"downloaded from huggingface.co/datasets/{repo}")
            return out_dir / "creditcard.csv"
        except Exception as exc:  # try the next mirror
            last = exc
    raise SystemExit(f"all mirrors failed: {last}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "creditcard.csv"
    if target.exists():
        verify(target)
        return
    path = from_kaggle(out) or from_mirror(out)
    try:
        verify(path)
    except SystemExit:
        path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    sys.exit(main())
