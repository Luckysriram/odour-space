#!/usr/bin/env bash
# Phase 3: like gnn.sh, but trains each ensemble member as its own run so an interrupted job resumes
# where it stopped (members with a best.pt are skipped). predict averages every best.pt under the run dir.
# Usage: bash src/chemprop_members.sh KIND SEED [extra chemprop train args...]
# Env: EPOCHS (60), ENSEMBLE (5), NAME (chemprop_tuned), FEATURIZER (e.g. rdkit_2d; passed to train and predict),
#      PREDICT_EXTRA (extra predict args, e.g. "--multi-hot-atom-featurizer-mode V2" for CheMeleon),
#      SPLITDIR (data/splits), DESC_PREFIX (columns with this prefix are extra descriptors, not targets, e.g. shp_),
#      PARALLEL (members trained at once, default 1), VAL_PREDS=1 (also write results/<name>_<split>_s<seed>_val_preds.csv)
set -euo pipefail
KIND=${1:-random}; SEED=${2:-0}; shift $(( $# < 2 ? $# : 2 )) || true
EPOCHS=${EPOCHS:-60}; ENSEMBLE=${ENSEMBLE:-5}; NAME=${NAME:-chemprop_tuned}
FEAT=(); [ -n "${FEATURIZER:-}" ] && FEAT=(--molecule-featurizers "$FEATURIZER")
P=${SPLITDIR:-data/splits}/${KIND}_s${SEED}
OUT=runs/${NAME}_${KIND}_s${SEED}
COLS=$(head -1 ${P}_train.csv | cut -d, -f2- | tr ',' '\n')
if [ -n "${DESC_PREFIX:-}" ]; then
  TARGETS=$(echo "$COLS" | grep -v "^${DESC_PREFIX}" | tr '\n' ' ')
  DESC=(--descriptors-columns $(echo "$COLS" | grep "^${DESC_PREFIX}" | tr '\n' ' '))
else
  TARGETS=$(echo "$COLS" | tr '\n' ' '); DESC=()
fi
mkdir -p "$OUT"

train_member() {
  local k=$1 M=$OUT/m$1; shift
  if [ -n "$(find "$M" -name best.pt 2>/dev/null)" ]; then echo "member $k already trained"; return; fi
  rm -rf "$M"
  chemprop train \
    --data-path ${P}_train.csv ${P}_val.csv ${P}_test.csv \
    --task-type classification \
    --smiles-columns smiles --target-columns $TARGETS \
    --epochs $EPOCHS --ensemble-size 1 \
    --data-seed $SEED --pytorch-seed $((100 * SEED + k)) \
    --output-dir "$M" "${FEAT[@]}" "${DESC[@]}" "$@" > "$OUT/m$k.log" 2>&1 || { echo "member $k FAILED (see $OUT/m$k.log)"; return 1; }
  echo "member $k done $(date +%H:%M)"
}
PAR=${PARALLEL:-1}
for k in $(seq 0 $((ENSEMBLE - 1))); do
  train_member $k "$@" &
  if (( (k + 1) % PAR == 0 )); then wait; fi
done
wait

[ "$(find "$OUT" -name best.pt | wc -l)" -eq "$ENSEMBLE" ] || { echo "expected $ENSEMBLE models in $OUT"; exit 1; }
chemprop predict --test-path ${P}_test.csv --smiles-columns smiles \
  --model-paths $OUT --preds-path results/${NAME}_${KIND}_s${SEED}_preds.csv "${FEAT[@]}" "${DESC[@]}" ${PREDICT_EXTRA:-}

if [ "${VAL_PREDS:-0}" = 1 ]; then
  chemprop predict --test-path ${P}_val.csv --smiles-columns smiles \
    --model-paths $OUT --preds-path results/${NAME}_${KIND}_s${SEED}_val_preds.csv "${FEAT[@]}" "${DESC[@]}" ${PREDICT_EXTRA:-}
fi
python src/score_preds.py ${P}_test.csv results/${NAME}_${KIND}_s${SEED}_preds.csv --descriptor-prefix "${DESC_PREFIX:-}" \
  --name $NAME --split $KIND --seed $SEED
