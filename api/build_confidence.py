"""Package the step-20 confidence results for the API: api/confidence.json holds the served model's training SMILES
(random_s0 train, for similarity to the training set), the yes/no threshold chosen on random_s0 validation, and the
novelty bins with how often confident predictions were right in testing (results/confidence.json, src/confidence.py).
Usage: python api/build_confidence.py   (after python src/confidence.py)"""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
r = json.load(open(ROOT / "results/confidence.json"))
out = {"threshold": round(r["api_threshold"]["random_s0"], 3),
       "threshold_note": "chosen on the served model's validation set to maximise F1 over all labels (src/confidence.py, section C)",
       "novelty": r["novelty"],
       "train_smiles": pd.read_csv(ROOT / "data/splits/random_s0_train.csv").smiles.tolist()}
json.dump(out, open(ROOT / "api/confidence.json", "w"))
print({k: v for k, v in out.items() if k != "train_smiles"}, len(out["train_smiles"]), "training molecules")
