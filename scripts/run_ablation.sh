#!/usr/bin/env bash
# Ablation study of PI-DGT and UA-SFP.
set -e
CONFIG=${CONFIG:-configs/default.yaml}
DATA=${DATA:-data/generated}
OUT=${OUT:-runs/ablation}

python scripts/train.py --config "$CONFIG" --data "$DATA" --out "$OUT/full"
python scripts/train.py --config "$CONFIG" --data "$DATA" --out "$OUT/no_global_attention" --set model.global_attention=false
python scripts/train.py --config "$CONFIG" --data "$DATA" --out "$OUT/no_damage_gate"      --set model.damage_gate=false
python scripts/train.py --config "$CONFIG" --data "$DATA" --out "$OUT/no_heterogeneity"    --set model.heterogeneous=false
python scripts/train.py --config "$CONFIG" --data "$DATA" --out "$OUT/no_path_bias"        --set model.path_bias=false
python scripts/train.py --config "$CONFIG" --data "$DATA" --out "$OUT/no_energy"           --set train.lambda_en=0
python scripts/train.py --config "$CONFIG" --data "$DATA" --out "$OUT/no_equilibrium"      --set train.lambda_eq=0
python scripts/train.py --config "$CONFIG" --data "$DATA" --out "$OUT/no_class_weight"     --set train.w1=1.0

python scripts/run_uasfp.py --config "$CONFIG" --data "$DATA" --runs "$OUT/full" --triggers none uasfp
