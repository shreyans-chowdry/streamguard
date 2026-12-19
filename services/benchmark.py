"""Exercise both model schedules against a local disposable broker."""

import argparse
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from services.audit import readback
from training.data import DATA


def trial(args, rate, workers):
    topic = "benchmark-" + uuid.uuid4().hex
    n = rate * (args.seconds + args.warmup)
    if not 0 < n <= 284807 or args.seconds <= 0 or args.warmup < 0:
        raise ValueError("Choose a positive duration within the CSV")
    base = [sys.executable, "-m"]
    options = ["--topic", topic, "--limit", str(n), "--broker", args.broker]
    with subprocess.Popen(
        [
            *base,
            "services.live",
            *options,
            "--workers",
            str(workers),
            "--idle",
            "45",
            "--metrics-port",
            "0",
        ],
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            if not child.stdout.readline().startswith("Ready 0"):
                raise RuntimeError("Scorer failed at startup")
            subprocess.run(
                [*base, "services.replay", str(DATA), *options, "--rate", str(rate)],
                check=True,
                stdout=subprocess.DEVNULL,
                timeout=args.seconds + args.warmup + 90,
            )
            child.wait(timeout=120)
            if child.returncode:
                raise RuntimeError("Scoring failed")
            finished = time.time_ns()
        finally:
            if child.poll() is None:
                child.kill()
    _, _, times = readback(args.broker, topic, n)
    start = rate * args.warmup
    elapsed = (times[1, -1] - times[0, start]) / 1e9
    latency = (times[1, start:] - times[0, start:]) / 1e6
    return dict(
        rate=rate,
        workers=workers,
        rows=n,
        warmup=args.warmup,
        score_per_second=round((n - start) / elapsed, 2),
        p50_p99_ms=np.percentile(latency, [50, 99]).round(3).tolist(),
        total_seconds_including_shutdown=round((finished - times[0, 0]) / 1e9, 3),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--broker", default="127.0.0.1:19092")
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("artifacts/benchmark.jsonl"))
    args = p.parse_args()
    with args.out.open("x") as f:
        for _ in range(args.repeat):
            for workers in [1, 2]:
                for rate in [500, 1000, 2000, 4000]:
                    line = json.dumps(trial(args, rate, workers))
                    print(line, flush=True)
                    print(line, file=f, flush=True)
