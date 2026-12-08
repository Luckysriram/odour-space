"""Phase 7, step 26b: do 3D shape descriptors help? logreg_desc (Morgan counts + RDKit 2D descriptors, C=0.1) with
  + shape (23: inertia/shape indices + USR) and + full3d (651: shape + WHIM, 3D autocorrelation, RDF, MoRSE),
averaged over conformers (src/shape3d.py). Added features scaled like the 2D descriptors (train median imputation,
standardise, clip +-5 SD). Variant chosen on validation macro ROC (mean over 3 seeds x 2 splits); test reported for all.
Writes results/shape_eval.md and results/logreg_shape_{split}_s{seed}.json for the validation-chosen variant.
Usage: python src/shape_eval.py"""
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from baseline import load_split, featurize, descriptors, DescriptorScaler
from score_preds import macro

S = np.load("data/shape3d.npz"); POS = {s: i for i, s in enumerate(S["smiles"])}
def extra(smiles, key): return S[key][[POS[s] for s in smiles]].astype(float)

def fit_predict(Xtr, Ytr, Xs):
    keep = Ytr.std(0) > 0
    m = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=3000), n_jobs=-1).fit(Xtr, Ytr[:, keep])
    out = []
    for X in Xs:
        P = np.tile(Ytr.mean(0), (len(X), 1)).astype(float); P[:, keep] = m.predict_proba(X); out.append(P)
    return out

if __name__ == "__main__":
    rows = []
    for split in ("random", "scaffold"):
        for seed in (0, 1, 2):
            (tr, va, te), labels = load_split(split, seed)
            ds = DescriptorScaler().fit(descriptors(tr.smiles))
            base = {p: np.hstack([featurize(d.smiles), ds.transform(descriptors(d.smiles))]) for p, d in (("tr", tr), ("va", va), ("te", te))}
            for name, key in (("base (logreg_desc)", None), ("+ shape", "shape"), ("+ full3d", "full3d")):
                if key:
                    sc = DescriptorScaler().fit(extra(tr.smiles, key))
                    X = {p: np.hstack([base[p], sc.transform(extra(d.smiles, key))]) for p, d in (("tr", tr), ("va", va), ("te", te))}
                else:
                    X = base
                Pv, Pt = fit_predict(X["tr"], tr[labels].values, [X["va"], X["te"]])
                rv, pv, _ = macro(va[labels].values, Pv); rt, pt, _ = macro(te[labels].values, Pt)
                rows.append({"split": split, "seed": seed, "features": name, "val_roc": rv, "val_pr": pv, "test_roc": rt, "test_pr": pt})
                print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    t = r.groupby(["split", "features"], sort=False).mean(numeric_only=True).drop(columns="seed").round(4)
    choice = r[r.features != "base (logreg_desc)"].groupby("features").val_roc.mean().idxmax()
    base_val = r[r.features == "base (logreg_desc)"].val_roc.mean(); ch_val = r[r.features == choice].val_roc.mean()
    g = r.pivot_table(index=["split", "seed"], columns="features", values=["test_roc", "test_pr"])
    gain = pd.DataFrame({"test_roc_gain": g["test_roc"][choice] - g["test_roc"]["base (logreg_desc)"],
                         "test_pr_gain": g["test_pr"][choice] - g["test_pr"]["base (logreg_desc)"]}).round(4)
    for _, x in r[r.features == choice].iterrows():
        json.dump({"model": "logreg_shape", "split": x.split, "seed": int(x.seed), "macro_roc_auc": x.test_roc, "macro_pr_auc": x.test_pr,
                   "note": f"logreg_desc {choice} (src/shape_eval.py), chosen on validation"}, open(f"results/logreg_shape_{x.split}_s{x.seed}.json", "w"), indent=2)
    md = ["# 3D shape descriptors (phase 7, step 26)", "", "logreg_desc with extra 3D descriptors averaged over up to 5 conformers. Mean of 3 seeds.", "",
          t.to_markdown(), "", f"Chosen on validation: **{choice}** (mean validation ROC {ch_val:.4f} vs {base_val:.4f} without).", "",
          "Test gain of the chosen variant over logreg_desc, per seed:", "", gain.to_markdown(), ""]
    open("results/shape_eval.md", "w").write("\n".join(md)); print("\n".join(md))
