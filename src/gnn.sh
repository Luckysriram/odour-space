#!/usr/bin/env bash
# Phase 3: Chemprop v2 on the saved splits. Run after `python src/splits.py`.
# Usage: bash src/gnn.sh random 0 [extra chemprop train args...]
# Env overrides: EPOCHS (default 60), ENSEMBLE (default 5), NAME (default chemprop) -> runs/${NAME}_${KIND}_s${SEED},
#   FEATURIZER (e.g. rdkit_2d; passed to both train and predict)
set -euo pipefail
KIND=${1:-random}; SEED=${2:-0}; shift $(( $# < 2 ? $# : 2 )) || true
EPOCHS=${EPOCHS:-60}; ENSEMBLE=${ENSEMBLE:-5}; NAME=${NAME:-chemprop}
FEAT=(); [ -n "${FEATURIZER:-}" ] && FEAT=(--molecule-featurizers "$FEATURIZER")
P=data/splits/${KIND}_s${SEED}
OUT=runs/${NAME}_${KIND}_s${SEED}
TARGETS=$(head -1 ${P}_train.csv | cut -d, -f2- | tr ',' ' ')
rm -rf "$OUT"

chemprop train \
  --data-path ${P}_train.csv ${P}_val.csv ${P}_test.csv \
  --task-type classification \
  --smiles-columns smiles --target-columns $TARGETS \
  --epochs $EPOCHS --ensemble-size $ENSEMBLE \
  --data-seed $SEED --pytorch-seed $SEED \
  --output-dir $OUT "${FEAT[@]}" "$@"

chemprop predict --test-path ${P}_test.csv --smiles-columns smiles \
  --model-paths $OUT --preds-path results/${NAME}_${KIND}_s${SEED}_preds.csv "${FEAT[@]}"

python src/score_preds.py ${P}_test.csv results/${NAME}_${KIND}_s${SEED}_preds.csv \
  --name $NAME --split $KIND --seed $SEED
