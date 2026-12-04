"""Fingerprint baselines for multi-label odour prediction.
Trains on the saved splits from src/splits.py, so every model sees the same molecules,
and writes results/<model>_<split>_s<seed>.json in the same schema as score_preds.py.
Usage: python src/baseline.py [--split random|scaffold] [--seed 0]   (run python src/splits.py first)"""
import argparse, json, time
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

def load_split(kind, seed, root="data/splits"):
    parts = [pd.read_csv(f"{root}/{kind}_s{seed}_{p}.csv") for p in ("train", "val", "test")]
    labels = [c for c in parts[0].columns if c != "smiles"]
    return parts, labels

def featurize(smiles, radius=2, n_bits=2048):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    X = np.zeros((len(smiles), n_bits), dtype=np.float32)
    for i, s in enumerate(smiles):
        X[i] = gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s))
    return np.log1p(X)

def descriptors(smiles):
    """All RDKit 2D descriptors (Descriptors.CalcMolDescriptors); inf -> NaN. Raw, unscaled."""
    from rdkit.Chem import Descriptors
    D = pd.DataFrame([Descriptors.CalcMolDescriptors(Chem.MolFromSmiles(s)) for s in smiles]).astype(float)
    return D.replace([np.inf, -np.inf], np.nan).values

class DescriptorScaler:
    """Fit on train only: impute NaN with train median, standardise, clip to ±5 SD."""
    def fit(self, D):
        from sklearn.preprocessing import StandardScaler
        self.med = np.nanmedian(D, 0); self.sc = StandardScaler().fit(np.where(np.isnan(D), self.med, D)); return self
    def transform(self, D):
        return np.clip(np.nan_to_num(self.sc.transform(np.where(np.isnan(D), self.med, D))), -5, 5).astype(np.float32)

if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from score_preds import macro
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="random"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default="prior,logreg,rf,logreg_desc", help="comma-separated subset")
    a = ap.parse_args(); models = a.models.split(",")
    (tr, va, te), labels = load_split(a.split, a.seed)
    Xtr, Xte = featurize(tr.smiles), featurize(te.smiles)
    Ytr, Yte = tr[labels].values, te[labels].values

    def report(name, P, seconds=None):
        roc, pr, n = macro(Yte, P)
        out = {"model": name, "split": a.split, "seed": a.seed, "macro_roc_auc": roc, "macro_pr_auc": pr,
               "labels_scored": n, "n_train": len(tr), "n_test": len(te)}
        if seconds is not None: out["train_s"] = round(seconds, 1)
        json.dump(out, open(f"results/{name}_{a.split}_s{a.seed}.json", "w"), indent=2)
        pd.concat([te[["smiles"]].reset_index(drop=True), pd.DataFrame(P, columns=labels)], axis=1).to_csv(
            f"results/{name}_{a.split}_s{a.seed}_preds.csv", index=False)  # for per-label comparisons (src/per_label_compare.py)
        print(json.dumps(out))

    if "prior" in models:
        report("prior", np.tile(Ytr.mean(0), (len(te), 1)))
    if "logreg" in models:
        t = time.time()
        lr = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=2000), n_jobs=-1).fit(Xtr, Ytr)
        report("logreg", lr.predict_proba(Xte), time.time() - t)
    if "rf" in models:
        t = time.time()
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=1, max_features="sqrt", n_jobs=-1, random_state=a.seed).fit(Xtr, Ytr)
        report("rf", np.stack([p[:, 1] for p in rf.predict_proba(Xte)], 1), time.time() - t)
    if "logreg_desc" in models:  # chosen on validation in src/ablate.py: Morgan r2 counts + RDKit descriptors, C=0.1
        t = time.time()
        ds = DescriptorScaler().fit(descriptors(tr.smiles))
        Xtr_d, Xte_d = np.hstack([Xtr, ds.transform(descriptors(tr.smiles))]), np.hstack([Xte, ds.transform(descriptors(te.smiles))])
        lrd = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=3000), n_jobs=-1).fit(Xtr_d, Ytr)
        report("logreg_desc", lrd.predict_proba(Xte_d), time.time() - t)
