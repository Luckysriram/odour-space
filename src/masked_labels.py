"""Phase 7, step 25b: treat 'never asked' as unknown instead of 'no'.
Rule (from data/label_sources.csv, src/vocab_labels.py): for molecules described only by Leffingwell, a word Leffingwell's
vocabulary doesn't have, and that at most 2 Leffingwell-only molecules carry anyway, is unknown unless the molecule is
positive for it. GoodScents' vocabulary covers the 138 words, so its molecules keep all labels.
build_mask(smiles, labels) -> boolean array, True = known.
Experiment: logreg_desc trained on all labels vs with unknown entries left out of each label's fit, 3 seeds x 2 splits.
Scored on (a) the usual test labels, (b) known entries only. Writes results/masked_labels.md.
Usage: python src/masked_labels.py"""
import numpy as np, pandas as pd
MAX_LF_ONLY_POS = 2

def unknown_labels_for_lf_only():
    t = pd.read_csv("data/label_sources.csv")
    return t.label[(~t.lf_vocab) & (t.pos_lf_only <= MAX_LF_ONLY_POS)].tolist()

def build_mask(smiles, labels, Y=None):
    src = pd.read_csv("data/external/molecule_sources.csv").set_index("smiles")
    lf_only = (src.loc[smiles, "in_lf"].values & ~src.loc[smiles, "in_gs"].values)
    unk = set(unknown_labels_for_lf_only())
    M = np.ones((len(smiles), len(labels)), bool)
    cols = [j for j, l in enumerate(labels) if l in unk]
    M[np.ix_(lf_only, cols)] = False
    if Y is not None: M |= Y.astype(bool)  # a recorded positive is always known
    return M

def macro_masked(Y, P, M):
    from sklearn.metrics import roc_auc_score, average_precision_score
    r, p = [], []
    for j in range(Y.shape[1]):
        y, s = Y[M[:, j], j], P[M[:, j], j]
        if 0 < y.sum() < len(y): r.append(roc_auc_score(y, s)); p.append(average_precision_score(y, s))
    return float(np.mean(r)), float(np.mean(p)), len(r)

if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from joblib import Parallel, delayed
    from baseline import load_split, featurize, descriptors, DescriptorScaler
    from score_preds import macro
    print("unknown for Leffingwell-only molecules:", ", ".join(unknown_labels_for_lf_only()))
    def fit_one(X, y, m, Xte):
        X, y = X[m], y[m]
        if y.min() == y.max(): return np.full(len(Xte), y.mean())
        return LogisticRegression(C=0.1, max_iter=3000).fit(X, y).predict_proba(Xte)[:, 1]
    rows = []
    for split in ("random", "scaffold"):
        for seed in (0, 1, 2):
            (tr, va, te), labels = load_split(split, seed)
            ds = DescriptorScaler().fit(descriptors(tr.smiles))
            Xtr = np.hstack([featurize(tr.smiles), ds.transform(descriptors(tr.smiles))]); Xte = np.hstack([featurize(te.smiles), ds.transform(descriptors(te.smiles))])
            Ytr, Yte = tr[labels].values, te[labels].values
            Mtr, Mte = build_mask(tr.smiles, labels, Ytr), build_mask(te.smiles, labels, Yte)
            full = np.ones_like(Mtr)
            for name, M in (("all labels", full), ("unknowns left out", Mtr)):
                P = np.stack(Parallel(n_jobs=-1)(delayed(fit_one)(Xtr, Ytr[:, j], M[:, j], Xte) for j in range(len(labels))), 1)
                r1, p1, _ = macro(Yte, P); r2, p2, _ = macro_masked(Yte, P, Mte)
                rows.append({"split": split, "seed": seed, "training": name, "roc_usual": r1, "pr_usual": p1, "roc_known_only": r2, "pr_known_only": p2,
                             "train_entries_masked": int((~M).sum())})
            print(split, seed, rows[-2:], flush=True)
    r = pd.DataFrame(rows)
    t = r.groupby(["split", "training"]).mean(numeric_only=True).drop(columns="seed").round(4)
    g = r.pivot_table(index=["split", "seed"], columns="training", values=["roc_usual", "pr_usual", "roc_known_only", "pr_known_only"])
    gain = pd.DataFrame({m: g[m]["unknowns left out"] - g[m]["all labels"] for m in ("roc_usual", "pr_usual", "roc_known_only", "pr_known_only")}).round(4)
    md = ["# Unknown instead of 'no' (phase 7, step 25b)", "", f"Unknown for Leffingwell-only molecules: {', '.join(unknown_labels_for_lf_only())}.", "",
          "logreg_desc, test set. 'usual' = all test labels as before; 'known only' = test entries that are unknown under the same rule are left out of scoring.", "",
          t.to_markdown(), "", "Gain from leaving unknowns out of training, per seed:", "", gain.to_markdown(), ""]
    open("results/masked_labels.md", "w").write("\n".join(md)); print("\n".join(md))
