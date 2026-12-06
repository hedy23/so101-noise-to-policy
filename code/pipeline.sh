#!/usr/bin/env bash
# BC -> eval -> DAgger rounds -> final eval. Runs after expert collection finishes.
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
COLLECT_LOG="$1"
until grep -q "expert:" "$COLLECT_LOG" 2>/dev/null; do sleep 20; done
echo "== collection done: $(cat "$COLLECT_LOG")"

echo "== BC training"
$PY train.py --data data/bc --out w_bc.pt --epochs 14 --lr 1e-3
echo "== eval BC"
$PY collect.py --mode eval --policy w_bc.pt --start 900000 --n 48 --workers 8

PREV=w_bc.pt
DATA="data/bc"
for R in 1 2 3; do
  BETA=$(python -c "print({1:0.3,2:0.15,3:0.0}[$R])" 2>/dev/null || echo 0.2)
  echo "== DAgger round $R (beta $BETA)"
  $PY collect.py --mode dagger --policy $PREV --beta $BETA --start $((20000 + R*1000)) --n 120 --out data/dagger$R --workers 8
  DATA="$DATA data/dagger$R"
  $PY train.py --data $DATA --out w_dagger$R.pt --init $PREV --epochs 5 --lr 5e-4
  echo "== eval DAgger $R"
  $PY collect.py --mode eval --policy w_dagger$R.pt --start 900000 --n 48 --workers 8
  PREV=w_dagger$R.pt
done
echo "== final eval (100 unseen seeds)"
$PY collect.py --mode eval --policy $PREV --start 950000 --n 100 --workers 8
echo "PIPELINE DONE $PREV"
