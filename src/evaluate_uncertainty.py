"""Audit first-choice agreement on the served blend's random_s0 test set."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from api.blend_predictor import BlendPredictor
from api.chemprop_predictor import ChempropPredictor
from api.uncertainty import agreement
from src.score_preds import macro

ROOT = Path(__file__).resolve().parents[1]


def audit():
    torch.set_num_threads(2)
    assets = ROOT / "api"
    models = assets / "models"
    cp = ChempropPredictor(models / "chemprop", assets / "chemprop_assets.npz")
    model = BlendPredictor(cp, models)
    smiles = pd.read_csv(ROOT / "results/chemeleon_r2_random_s0_preds.csv").smiles.tolist()
    train = json.loads((assets / "confidence.json").read_text())["train_smiles"]
    indices = [model.index[s] for s in smiles]
    if len(smiles) != 492 or len(set(smiles)) != 492 or set(smiles).intersection(train):
        raise ValueError("Expected the 492 held-out random_s0 structures")
    if np.load(assets / "search_assets.npz")["train"][indices].any():
        raise ValueError("Training molecule in test set")
    predictions, votes = [], []
    for start in range(0, len(smiles), 16):
        parts = model.predict_parts(smiles[start:start + 16])
        batch = model.combine(parts)
        predictions.append(batch)
        for i, row in enumerate(batch):
            support = agreement(model.labels, int(row.argmax()), {k: v[i] for k, v in parts.items()})
            votes.append(support["votes"])
    p = np.vstack(predictions)
    y = model.true[indices].astype(int)
    hits = y[np.arange(len(p)), p.argmax(axis=1)]
    roc, pr, _ = macro(y, p)
    groups = {}
    for count in range(5):
        selected = hits[np.asarray(votes) == count]
        groups[count] = dict(molecules=len(selected), recorded=int(selected.sum()))
    return dict(split="random_s0", molecules=len(p), roc_auc=float(roc), pr_auc=float(pr),
                first_choice_votes=groups)


if __name__ == "__main__":
    result = json.dumps(audit(), indent=2)
    (ROOT / "results/phase8/uncertainty.json").write_text(result + "\n")
    print(result)
