"""Phase 6, step 19: label cleanup experiments (logistic regression + descriptors, the fast baseline).
  A. Are apparent synonyms used interchangeably? (co-occurrence)
  B. Consistency fixes (odorless with a smell; child word without its family's parent word), trained on cleaned
     labels and scored on the *untouched* test labels, so a gain means the model learned better, not an easier target.
  C. Odour families from data/label_taxonomy.csv: a direct family model vs grouping the fine predictions
     (max over member labels), for logreg_desc and the tuned Chemprop ensemble (saved test predictions).
Writes results/label_cleanup.md and results/label_cleanup.json.
Usage: python src/label_cleanup.py   (needs data/splits from src/splits.py; Chemprop rows need results/chemprop_tuned_*_preds.csv)"""
import json, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from baseline import load_split, featurize, descriptors, DescriptorScaler
from score_preds import macro

TAX = pd.read_csv("data/label_taxonomy.csv")
SYNONYMS = [("lily", "muguet"), ("cocoa", "chocolate"), ("garlic", "onion"), ("garlic", "alliaceous"), ("onion", "alliaceous"),
            ("cognac", "brandy"), ("dairy", "milky"), ("creamy", "milky"), ("meaty", "beefy"), ("orris", "violet"),
            ("mint", "cooling"), ("lactonic", "coconut"), ("fresh", "clean"), ("ethereal", "solvent")]
PARENT_MIN = 0.8  # complete child -> parent only where the training data already says the child almost always has the parent

def families(labels):
    """Family names (excluding 'general') and, for each, the indices of its member labels."""
    fam = TAX.set_index("label").loc[labels, "family"].values
    names = [f for f in dict.fromkeys(fam) if f != "general"]
    return names, [np.flatnonzero(fam == f) for f in names]

def family_targets(Y, groups):
    return np.stack([Y[:, g].max(1) for g in groups], 1)

def completion_rules(Y, labels):
    """(child, parent) index pairs: parent is the family's own label word; P(parent | child) >= PARENT_MIN in Y."""
    idx, fam = {l: i for i, l in enumerate(labels)}, TAX.set_index("label").family
    rules = []
    for l in labels:
        p = fam[l]
        if p == l or p not in idx: continue
        c, q = idx[l], idx[p]
        n = Y[:, c].sum()
        if n and Y[Y[:, c] == 1, q].mean() >= PARENT_MIN: rules.append((c, q))
    return rules

def clean(Y, labels, rules):
    Y = Y.copy(); n_parent = 0
    for c, q in rules:
        add = (Y[:, c] == 1) & (Y[:, q] == 0); Y[add, q] = 1; n_parent += int(add.sum())
    o = labels.index("odorless"); conflict = (Y[:, o] == 1) & (Y.sum(1) > 1)
    Y[conflict, o] = 0
    return Y, {"parent_added": n_parent, "odorless_removed": int(conflict.sum())}

def fit_predict(Xtr, Ytr, Xte):
    keep = Ytr.std(0) > 0  # a label with no positives after a split can't be fitted
    P = np.tile(Ytr.mean(0), (len(Xte), 1)).astype(float)
    P[:, keep] = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=3000), n_jobs=-1).fit(Xtr, Ytr[:, keep]).predict_proba(Xte)
    return P

def section_a(labels):
    Y = pd.read_csv("data/clean.csv")[labels].values
    rows = []
    for a, b in SYNONYMS:
        ya, yb = Y[:, labels.index(a)], Y[:, labels.index(b)]
        both = int((ya & yb).sum())
        rows.append({"a": a, "b": b, "n_a": int(ya.sum()), "n_b": int(yb.sum()), "both": both,
                     "jaccard": round(both / int((ya | yb).sum()), 2), "P(b|a)": round(both / ya.sum(), 2), "P(a|b)": round(both / yb.sum(), 2)})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    (tr0, _, _), labels = load_split("random", 0)
    names, groups = families(labels)
    syn = section_a(labels)
    rows, fam_rows, changes = [], [], {}
    for split in ("random", "scaffold"):
        for seed in (0, 1, 2):
            (tr, va, te), _ = load_split(split, seed)
            ds = DescriptorScaler().fit(descriptors(tr.smiles))
            Xtr = np.hstack([featurize(tr.smiles), ds.transform(descriptors(tr.smiles))])
            Xte = np.hstack([featurize(te.smiles), ds.transform(descriptors(te.smiles))])
            Ytr, Yte = tr[labels].values, te[labels].values
            rules = completion_rules(Ytr, labels)
            Ytr_c, ch = clean(Ytr, labels, rules); Yte_c, _ = clean(Yte, labels, rules)
            changes[f"{split}_s{seed}"] = {**ch, "rules": len(rules)}
            P_raw, P_cln = fit_predict(Xtr, Ytr, Xte), fit_predict(Xtr, Ytr_c, Xte)
            for train, P in (("raw", P_raw), ("cleaned", P_cln)):
                for test, Y in (("raw", Yte), ("cleaned", Yte_c)):
                    roc, pr, _ = macro(Y, P)
                    rows.append({"split": split, "seed": seed, "train_labels": train, "test_labels": test, "roc": roc, "pr": pr})
            # C. families
            Ftr, Fte = family_targets(Ytr, groups), family_targets(Yte, groups)
            cands = {"logreg_desc: direct family model": fit_predict(Xtr, Ftr, Xte),
                     "logreg_desc: max of fine predictions": family_targets(P_raw, groups)}
            cp = f"results/chemprop_tuned_{split}_s{seed}_preds.csv"
            if os.path.exists(cp):
                p = pd.read_csv(cp); assert (p.smiles.values == te.smiles.values).all()
                cands["chemprop_tuned: max of fine predictions"] = family_targets(p[labels].values, groups)
            for name, P in cands.items():
                roc, pr, n = macro(Fte, P)
                fam_rows.append({"split": split, "seed": seed, "model": name, "roc": roc, "pr": pr, "families": n})
            fine_roc, fine_pr, _ = macro(Yte, P_raw)
            fam_rows.append({"split": split, "seed": seed, "model": "logreg_desc: fine labels (reference)", "roc": fine_roc, "pr": fine_pr, "families": None})
            print(split, seed, changes[f"{split}_s{seed}"], flush=True)

    r, f = pd.DataFrame(rows), pd.DataFrame(fam_rows)
    agg = lambda d, k: d.groupby(k)[["roc", "pr"]].agg(["mean", "std"]).round(3)
    cons = agg(r, ["split", "train_labels", "test_labels"])
    fam = agg(f, ["split", "model"])
    # paired per-seed gain of cleaned over raw training, scored on raw test labels
    g = r[r.test_labels == "raw"].pivot_table(index=["split", "seed"], columns="train_labels", values=["roc", "pr"])
    gain = pd.DataFrame({"roc_gain": g["roc"]["cleaned"] - g["roc"]["raw"], "pr_gain": g["pr"]["cleaned"] - g["pr"]["raw"]}).round(4)
    fam_counts = pd.read_csv("data/clean.csv")[labels].values
    fam_counts = pd.Series(family_targets(fam_counts, groups).sum(0), index=names).sort_values(ascending=False)

    md = ["# Label cleanup (phase 6, step 19)", "",
          "Logistic regression on Morgan counts + RDKit descriptors (`logreg_desc`), 3 seeds per split, test set. "
          "Taxonomy: `data/label_taxonomy.csv` (138 labels → 20 odour families plus 'general').", "",
          "## A. Are apparent synonyms used interchangeably?", "", syn.to_markdown(index=False), "",
          "## B. Consistency fixes", "",
          f"Rules: odorless is removed when a molecule also has a smell; a child word gets its family's parent word "
          f"(e.g. banana → fruity) where the training data already has the parent on ≥{PARENT_MIN:.0%} of that child's molecules.", "",
          "Changes per split: " + json.dumps(changes), "", cons.to_markdown(), "",
          "Gain from training on cleaned labels, scored on untouched test labels (per seed):", "", gain.to_markdown(), "",
          "## C. Odour families", "", "Molecules per family: " + ", ".join(f"{k} {v}" for k, v in fam_counts.items()), "",
          fam.to_markdown(), ""]
    open("results/label_cleanup.md", "w").write("\n".join(md))
    json.dump({"consistency": rows, "families": fam_rows, "changes": changes}, open("results/label_cleanup.json", "w"), indent=1)
    print("\n".join(md))
