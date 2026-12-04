#!/usr/bin/env bash
# Phase 3: like gnn.sh, but trains each ensemble member as its own run so an interrupted job resumes
# where it stopped (members with a best.pt are skipped). predict averages every best.pt under the run dir.
# Usage: bash src/chemprop_members.sh KIND SEED [extra chemprop train args...]
# Env: EPOCHS (60), ENSEMBLE (5), NAME (chemprop_tuned), FEATURIZER (e.g. rdkit_2d; passed to train and predict),
#      PREDICT_EXTRA (extra predict args, e.g. "--multi-hot-atom-featurizer-mode V2" for CheMeleon)
set -euo pipefail
KIND=${1:-random}; SEED=${2:-0}; shift $(( $# < 2 ? $# : 2 )) || true
EPOCHS=${EPOCHS:-60}; ENSEMBLE=${ENSEMBLE:-5}; NAME=${NAME:-chemprop_tuned}
FEAT=(); [ -n "${FEATURIZER:-}" ] && FEAT=(--molecule-featurizers "$FEATURIZER")
P=data/splits/${KIND}_s${SEED}
OUT=runs/${NAME}_${KIND}_s${SEED}
TARGETS=$(head -1 ${P}_train.csv | cut -d, -f2- | tr ',' ' ')
mkdir -p "$OUT"

for k in $(seq 0 $((ENSEMBLE - 1))); do
  M=$OUT/m$k
  if [ -n "$(find "$M" -name best.pt 2>/dev/null)" ]; then echo "member $k already trained"; continue; fi
  rm -rf "$M"
  chemprop train \
    --data-path ${P}_train.csv ${P}_val.csv ${P}_test.csv \
    --task-type classification \
    --smiles-columns smiles --target-columns $TARGETS \
    --epochs $EPOCHS --ensemble-size 1 \
    --data-seed $SEED --pytorch-seed $((100 * SEED + k)) \
    --output-dir "$M" "${FEAT[@]}" "$@"
  echo "member $k done $(date +%H:%M)"
done

[ "$(find "$OUT" -name best.pt | wc -l)" -eq "$ENSEMBLE" ] || { echo "expected $ENSEMBLE models in $OUT"; exit 1; }
chemprop predict --test-path ${P}_test.csv --smiles-columns smiles \
  --model-paths $OUT --preds-path results/${NAME}_${KIND}_s${SEED}_preds.csv "${FEAT[@]}" ${PREDICT_EXTRA:-}

python src/score_preds.py ${P}_test.csv results/${NAME}_${KIND}_s${SEED}_preds.csv \
  --name $NAME --split $KIND --seed $SEED
