"""Package the intensity and pleasantness estimators for the API (phase 7, step 29).
Features ('all' in src/keller_eval.py, chosen by CV): Morgan counts + RDKit 2D descriptors + 23 3D shape descriptors +
the logit 138-label odour profile from logreg_desc trained on all of GS-LF. Ridge (alpha by CV) on the Keller 2016 panel
means (468 molecules; intensity at 1/1000 dilution, 410). Cross-validated accuracy (results/keller_eval.csv) is stored with it.
Writes api/perception.joblib.  Usage: python api/build_perception.py"""
import sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.multiclass import OneVsRestClassifier
from baseline import featurize, descriptors, DescriptorScaler

gs = pd.read_csv(ROOT / "data/clean.csv"); labels = [c for c in gs.columns if c != "smiles"]
k = pd.read_csv(ROOT / "data/external/keller_targets.csv"); k = k[k.smiles.isin(set(gs.smiles))].reset_index(drop=True)
gds = DescriptorScaler().fit(descriptors(gs.smiles))
prof = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=3000), n_jobs=-1).fit(np.hstack([featurize(gs.smiles), gds.transform(descriptors(gs.smiles))]), gs[labels].values)
S = np.load(ROOT / "data/shape3d.npz"); pos = {s: i for i, s in enumerate(S["smiles"])}
shape = S["shape"][[pos[s] for s in k.smiles]].astype(float)
D = descriptors(k.smiles); kds, sds = DescriptorScaler().fit(D), DescriptorScaler().fit(shape)
P = np.clip(prof.predict_proba(np.hstack([featurize(k.smiles), gds.transform(D)])), 1e-4, 1 - 1e-4)
X = np.hstack([featurize(k.smiles), kds.transform(D), sds.transform(shape), np.log(P / (1 - P))])
cv = pd.read_csv(ROOT / "results/keller_eval.csv"); cv = cv[cv.features == "all"].groupby("target")[["r", "r2"]].mean()
models = {}
for t in ("intensity", "pleasantness"):
    ok = k[t].notna().values
    models[t] = {"ridge": RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(X[ok], k[t].values[ok]), "cv_r": float(cv.loc[t, "r"]), "cv_r2": float(cv.loc[t, "r2"]),
                 "n": int(ok.sum()), "mean": float(k[t][ok].mean()), "sd": float(k[t][ok].std())}
    print(t, "alpha", models[t]["ridge"].alpha_, "CV r", round(models[t]["cv_r"], 3))
joblib.dump({"profile": prof, "gs_scaler": gds, "keller_scaler": kds, "shape_scaler": sds, "models": models,
             "note": "Keller & Vosshall 2016 panel (55 people), 0-100; intensity at 1/1000 dilution in paraffin oil"}, ROOT / "api/perception.joblib", compress=3)
print("saved", round((ROOT / "api/perception.joblib").stat().st_size / 1e6, 1), "MB")
