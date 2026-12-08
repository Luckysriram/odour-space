"""Phase 7, step 29b: can we predict how strong, how pleasant and how familiar a molecule smells (Keller 2016 panel means)?
Ridge regression (alpha by inner CV), 5-fold CV over molecules repeated 3 times; Pearson r and R^2 per target.
Feature sets:
  fp+desc     Morgan counts + RDKit 2D descriptors (as logreg_desc)
  +shape      plus the 23 3D shape descriptors (src/shape3d.py)
  profile     logit of a 138-label odour profile from logreg_desc trained on GS-LF with the fold's molecules removed
              (cross-fitted, so the profile is a real prediction for every Keller molecule: the 'transfer' of the big dataset)
  all         fp+desc + shape + profile
Writes results/keller_eval.md and results/keller_eval.csv.
Usage: python src/keller_eval.py"""
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import KFold
from baseline import featurize, descriptors, DescriptorScaler

TARGETS = ["intensity", "pleasantness", "familiarity"]

GS_CACHE = {}
def profile_model(exclude_smiles, gs):
    """138-label logreg_desc trained on GS-LF minus exclude_smiles; returns f(row indices into gs) -> logit profile."""
    if not GS_CACHE:
        GS_CACHE["fp"], GS_CACHE["D"] = featurize(gs.smiles), descriptors(gs.smiles)
    labels = [c for c in gs.columns if c != "smiles"]
    keep = ~gs.smiles.isin(exclude_smiles).values
    ds = DescriptorScaler().fit(GS_CACHE["D"][keep])
    X = np.hstack([GS_CACHE["fp"], ds.transform(GS_CACHE["D"])])
    m = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=3000), n_jobs=-1).fit(X[keep], gs[labels].values[keep])
    def predict(rows):
        P = np.clip(m.predict_proba(X[rows]), 1e-4, 1 - 1e-4); return np.log(P / (1 - P))
    return predict

if __name__ == "__main__":
    k = pd.read_csv("data/external/keller_targets.csv")
    desc_cols = [c for c in k.columns if c not in ("cid", "smiles") + tuple(TARGETS)]
    targets = TARGETS + desc_cols
    gs = pd.read_csv("data/clean.csv")
    k = k[k.smiles.isin(set(gs.smiles))].reset_index(drop=True)  # profiles are looked up by row in GS-LF (468 of 477)
    gpos = {s: i for i, s in enumerate(gs.smiles)}; grow = np.array([gpos[s] for s in k.smiles])
    S = np.load("data/shape3d.npz"); pos = {s: i for i, s in enumerate(S["smiles"])}
    from shape3d import describe
    shape = np.array([S["shape"][pos[s]] if s in pos else describe(s, 5)[0] for s in k.smiles], float)
    fp = featurize(k.smiles); D = descriptors(k.smiles)
    rows, preds = [], {}
    for rep in range(3):
        for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=rep).split(k)):
            prof = profile_model(set(k.smiles.iloc[te]), gs)   # GS-LF without this fold's molecules
            P_tr, P_te = prof(grow[tr]), prof(grow[te])
            ds = DescriptorScaler().fit(D[tr]); ss = DescriptorScaler().fit(shape[tr])
            base_tr, base_te = np.hstack([fp[tr], ds.transform(D[tr])]), np.hstack([fp[te], ds.transform(D[te])])
            sets = {"fp+desc": (base_tr, base_te),
                    "+shape": (np.hstack([base_tr, ss.transform(shape[tr])]), np.hstack([base_te, ss.transform(shape[te])])),
                    "profile": (P_tr, P_te),
                    "all": (np.hstack([base_tr, ss.transform(shape[tr]), P_tr]), np.hstack([base_te, ss.transform(shape[te]), P_te]))}
            for name, (Xtr, Xte) in sets.items():
                for t in targets:
                    y = k[t].values; okr, oke = ~np.isnan(y[tr]), ~np.isnan(y[te])
                    m = RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(Xtr[okr], y[tr][okr])
                    p = m.predict(Xte[oke])
                    preds.setdefault((rep, name, t), []).append((te[oke], p))
            print("rep", rep, "fold", f, flush=True)
    for (rep, name, t), parts in preds.items():
        idx = np.concatenate([i for i, _ in parts]); p = np.concatenate([q for _, q in parts]); y = k[t].values[idx]
        rows.append({"rep": rep, "features": name, "target": t, "r": pearsonr(y, p)[0], "r2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), "n": len(y)})
    r = pd.DataFrame(rows); r.to_csv("results/keller_eval.csv", index=False)
    t = r.groupby(["target", "features"], sort=False)[["r", "r2"]].mean().unstack("features").round(3)
    t = t.reindex(targets)
    md = ["# Intensity, pleasantness, familiarity and Keller's 20 descriptors (phase 7, step 29)", "",
          f"Keller & Vosshall 2016 panel means ({len(k)} molecules that are also in GS-LF; intensity at 1/1000 dilution for {k.intensity.notna().sum()}). "
          "Ridge regression, 5-fold CV over molecules × 3 repeats; Pearson r and R² on out-of-fold predictions. "
          "'profile' = logit of a 138-label odour profile from a model trained on GS-LF without the fold's molecules.", "",
          t.to_markdown(), ""]
    open("results/keller_eval.md", "w").write("\n".join(md)); print("\n".join(md))
