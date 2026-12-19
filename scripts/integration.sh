#!/usr/bin/env bash
set -eu
root=artifacts/demo
topic="demo-$(date +%s)-$$"
python -m training.pair --fixture --root "$root"
python -m services.live --root "$root" --topic "$topic" --limit 5000 --idle 60 > "$root/start.log" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..60}; do
  if grep -q '^Ready' "$root/start.log"; then break; fi
  kill -0 "$pid"
  sleep 1
done
grep -q '^Ready' "$root/start.log"
python -m services.replay "$root/synthetic.csv" --broker 127.0.0.1:19092 --topic "$topic" --rate 2000
wait "$pid"
trap - EXIT
python -m services.live --root "$root" --topic "$topic" --limit 12000 --idle 30 --workers 2
python -m services.audit --root "$root" --csv "$root/synthetic.csv" --topic "$topic"
