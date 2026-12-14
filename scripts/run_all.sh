#!/usr/bin/env bash
# Full pipeline: data generation, training, path identification and mechanism studies.
set -e
CONFIG=${CONFIG:-configs/default.yaml}
DATA=${DATA:-data/generated}
RUNS=${RUNS:-runs/pidgt}

python scripts/generate_dataset.py --config "$CONFIG" --out "$DATA"
python scripts/train.py --config "$CONFIG" --data "$DATA" --out "$RUNS"
python scripts/run_uasfp.py --config "$CONFIG" --data "$DATA" --runs "$RUNS"
python scripts/coupling_study.py --config "$CONFIG" --out results/coupling_study.json
python scripts/parametric_study.py --config "$CONFIG" --out results/parametric_study.json
