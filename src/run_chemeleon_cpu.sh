#!/usr/bin/env bash
# Phase 6, step 24b: one fine-tuned CheMeleon model (pretrained foundation message passing, Chemprop --from-foundation)
# per split/seed on CPU (~37 min each). Recipe fixed in advance: CheMeleon defaults (V2 atom features, mean aggregation,
# 2048-d, depth 6), default FFN and learning-rate schedule, 40 epochs, best epoch by validation loss, no extra descriptors.
# Resumable: finished split/seeds are skipped. Compare against single members of chemprop_tuned (src/compare_single.py).
set -uo pipefail
source .venv/bin/activate
for SEED in 0 1 2; do for KIND in scaffold random; do
  [ -f results/chemeleon_single_${KIND}_s${SEED}.json ] && { echo "skip $KIND $SEED"; continue; }
  EPOCHS=40 ENSEMBLE=1 NAME=chemeleon_single PREDICT_EXTRA="--multi-hot-atom-featurizer-mode V2" \
    bash src/chemprop_members.sh $KIND $SEED --from-foundation CHEMELEON --multi-hot-atom-featurizer-mode V2 \
    > logs/chemeleon_single_${KIND}_s${SEED}.log 2>&1 && echo "done $KIND $SEED $(date +%H:%M)" || echo "FAILED $KIND $SEED"
done; done
