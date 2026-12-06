#!/usr/bin/env bash
# Full training run: expert demos -> BC -> 3 DAgger rounds -> final eval on 100 unseen seeds.
# Same seeds and settings as the run that produced weights/. Takes ~5 h on a laptop CPU.
#   usage: bash pipeline.sh            (run from anywhere)
#   PY=/path/to/python bash pipeline.sh
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
W=${WORKERS:-8}

echo "== expert demonstrations (480 episodes, DART noise 0.015)"
$PY collect.py --mode expert --start 10000 --n 480 --noise 0.015 --out data/bc --workers $W

echo "== BC training"
$PY train.py --data data/bc --out w_bc.pt --epochs 14 --lr 1e-3
echo "== eval BC"
$PY collect.py --mode eval --policy w_bc.pt --start 900000 --n 48 --workers $W

PREV=w_bc.pt
DATA="data/bc"
BETAS=(0 0.3 0.15 0.0)
for R in 1 2 3; do
  BETA=${BETAS[$R]}
  echo "== DAgger round $R (beta $BETA)"
  $PY collect.py --mode dagger --policy $PREV --beta $BETA --start $((20000 + R*1000)) --n 120 --out data/dagger$R --workers $W
  DATA="$DATA data/dagger$R"
  $PY train.py --data $DATA --out w_dagger$R.pt --init $PREV --epochs 5 --lr 5e-4
  echo "== eval DAgger $R"
  $PY collect.py --mode eval --policy w_dagger$R.pt --start 900000 --n 48 --workers $W
  PREV=w_dagger$R.pt
done

echo "== final eval (100 unseen seeds)"
$PY collect.py --mode eval --policy $PREV --start 950000 --n 100 --workers $W --csv ../results/final_eval_100.csv
echo "PIPELINE DONE $PREV"
