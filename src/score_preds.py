"""Score a predictions CSV against a test CSV with the same macro metrics as baseline.py,
and save results/<name>_<split>_s<seed>.json.
Usage: python src/score_preds.py TEST.csv PREDS.csv --name chemprop --split random --seed 0"""
import argparse, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

def macro(Y, P):
    keep = [j for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y)]
    return (float(np.mean([roc_auc_score(Y[:, j], P[:, j]) for j in keep])),
            float(np.mean([average_precision_score(Y[:, j], P[:, j]) for j in keep])), len(keep))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for a in ("test", "preds"): ap.add_argument(a)
    ap.add_argument("--name"); ap.add_argument("--split"); ap.add_argument("--seed", type=int)
    ap.add_argument("--descriptor-prefix", default="")
    a = ap.parse_args()
    t, p = pd.read_csv(a.test), pd.read_csv(a.preds)
    if not t.smiles.equals(p.smiles):
        raise ValueError("Prediction SMILES must match the test rows in order")
    labels = [c for c in t.columns if c != "smiles" and
              not (a.descriptor_prefix and c.startswith(a.descriptor_prefix))]
    roc, pr, n = macro(t[labels].values, p[labels].values)
    out = {"model": a.name, "split": a.split, "seed": a.seed, "macro_roc_auc": roc, "macro_pr_auc": pr, "labels_scored": n}
    json.dump(out, open(f"results/{a.name}_{a.split}_s{a.seed}.json", "w"), indent=2)
    print(out)
