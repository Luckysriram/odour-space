"""Predicted odour profiles of all 4,919 known molecules for smell search and substitutes (phase 6, steps 22-23).
Writes api/search_assets.npz: P (served model's probabilities: the Chemprop + OpenPOM average when api/models/openpom exists; float16, same order as api/chemprop_assets.npz)
and train (whether the molecule was in the served model's training set, random_s0 train; for those, P is a fit,
not a prediction).
Usage: python api/build_search_assets.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from api.chemprop_predictor import ChempropPredictor
pr = ChempropPredictor(ROOT / "api/models/chemprop", ROOT / "api/chemprop_assets.npz")
if (ROOT / "api/models/openpom").exists():  # served model: the Chemprop + OpenPOM average
    from api.combined_predictor import CombinedPredictor
    pr = CombinedPredictor(pr, ROOT / "api/models/openpom")
print("profiles from", type(pr).__name__)
P = np.concatenate([pr.predict_many(pr.smiles[i:i + 256]) for i in range(0, len(pr.smiles), 256)])
train = np.isin(pr.smiles, pd.read_csv(ROOT / "data/splits/random_s0_train.csv").smiles)
np.savez_compressed(ROOT / "api/search_assets.npz", P=P.astype(np.float16), train=train)
print(P.shape, train.sum(), "training molecules", (ROOT / "api/search_assets.npz").stat().st_size / 1e6, "MB")
