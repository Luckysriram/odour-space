"""Per-label test ROC-AUC for the logistic-regression baseline, mean over seeds 0-2, both splits.
Writes results/per_label_logreg.csv and prints the best and worst 10 labels (random split).
Labels with < 40 positives in the full data have only 3-4 in a 492-molecule test set: their AUC is noisy.
Usage: python src/per_label.py"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_auc_score
from baseline import load_split, featurize

if __name__ == "__main__":
    total = pd.read_csv("data/clean.csv").drop(columns="smiles").sum()
    out = {}
    for kind in ("random", "scaffold"):
        aucs, npos = [], []
        for seed in (0, 1, 2):
            (tr, _, te), labels = load_split(kind, seed)
            m = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=2000), n_jobs=-1).fit(featurize(tr.smiles), tr[labels].values)
            P, Y = m.predict_proba(featurize(te.smiles)), te[labels].values
            aucs.append([roc_auc_score(Y[:, j], P[:, j]) if 0 < Y[:, j].sum() < len(Y) else np.nan for j in range(len(labels))])
            npos.append(Y.sum(0))
        out[f"{kind}_auc"] = np.nanmean(aucs, 0)
        out[f"{kind}_test_pos"] = np.mean(npos, 0)
    df = pd.DataFrame(out, index=labels); df.insert(0, "positives_total", total[labels].values)
    df = df.sort_values("random_auc", ascending=False); df.round(4).to_csv("results/per_label_logreg.csv")
    df["random_drop"] = df.random_auc - df.scaffold_auc
    cols = ["positives_total", "random_test_pos", "random_auc", "scaffold_auc"]
    pd.set_option("display.width", 120)
    print("best 10 (random split, test):\n", df[cols].head(10).round(3).to_string())
    print("\nworst 10 (random split, test):\n", df[cols].tail(10).round(3).to_string())
    print("\nbiggest random -> scaffold drops (labels scored on both):\n", df.dropna().nlargest(10, "random_drop")[cols + ["random_drop"]].round(3).to_string())
    r = df[["positives_total", "random_auc"]].corr(method="spearman").iloc[0, 1]
    print(f"\nSpearman(label frequency, random AUC) = {r:.2f}; saved results/per_label_logreg.csv")
