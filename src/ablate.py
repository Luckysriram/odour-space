"""Phase 2 ablations, scored on the VALIDATION sets only (test stays untouched for the final table).
Variants: Morgan radius 1/2/3, binary bits vs counts, + RDKit descriptors, logreg C, a small MLP.
Every variant runs on both splits × seeds 0-2. Writes results/ablation_val.csv and results/ablation_val.md.
Usage: python src/ablate.py"""
import time, warnings
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from baseline import load_split
from score_preds import macro
RDLogger.DisableLog("rdApp.*"); warnings.filterwarnings("ignore")

def morgan(mols, radius, counts, n_bits=2048):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    if counts:
        return np.log1p(np.stack([gen.GetCountFingerprintAsNumPy(m) for m in mols]).astype(np.float32))
    return np.stack([gen.GetFingerprintAsNumPy(m) for m in mols]).astype(np.float32)

def descriptors(mols):
    D = pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in mols]).astype(float)
    return D.replace([np.inf, -np.inf], np.nan).values

def logreg(C):
    return lambda: OneVsRestClassifier(LogisticRegression(C=C, max_iter=3000), n_jobs=-1)

def mlp(seed):
    return MLPClassifier(hidden_layer_sizes=(512,), alpha=1e-3, batch_size=128, learning_rate_init=1e-3,
                         max_iter=200, early_stopping=True, n_iter_no_change=10, random_state=seed)

if __name__ == "__main__":
    clean = pd.read_csv("data/clean.csv")
    mols = [Chem.MolFromSmiles(s) for s in clean.smiles]
    pos = {s: i for i, s in enumerate(clean.smiles)}
    t = time.time()
    F = {"r1_counts": morgan(mols, 1, True), "r2_counts": morgan(mols, 2, True),
         "r3_counts": morgan(mols, 3, True), "r2_bits": morgan(mols, 2, False)}
    D = descriptors(mols)
    print(f"features computed in {time.time() - t:.0f}s; descriptors: {D.shape[1]}")

    # (name, feature key, use descriptors, model factory taking seed)
    variants = [("logreg C=0.1 r1 counts", "r1_counts", False, lambda s: logreg(0.1)()),
                ("logreg C=0.1 r2 counts (baseline)", "r2_counts", False, lambda s: logreg(0.1)()),
                ("logreg C=0.1 r3 counts", "r3_counts", False, lambda s: logreg(0.1)()),
                ("logreg C=0.1 r2 bits", "r2_bits", False, lambda s: logreg(0.1)()),
                ("logreg C=0.03 r2 counts", "r2_counts", False, lambda s: logreg(0.03)()),
                ("logreg C=0.3 r2 counts", "r2_counts", False, lambda s: logreg(0.3)()),
                ("logreg C=0.1 r2 counts + descriptors", "r2_counts", True, lambda s: logreg(0.1)()),
                ("logreg C=0.1 descriptors only", None, True, lambda s: logreg(0.1)()),
                ("MLP 512 r2 counts", "r2_counts", False, mlp),
                ("MLP 512 r2 counts + descriptors", "r2_counts", True, mlp)]
    rows = []
    for kind in ("random", "scaffold"):
        for seed in (0, 1, 2):
            (tr, va, _), labels = load_split(kind, seed)
            itr, iva = [pos[s] for s in tr.smiles], [pos[s] for s in va.smiles]
            Ytr, Yva = tr[labels].values, va[labels].values
            # descriptors: impute with train median, standardise on train, clip outliers
            med = np.nanmedian(D[itr], 0)
            Dfill = np.where(np.isnan(D), med, D)
            sc = StandardScaler().fit(Dfill[itr])
            Dz = np.clip(np.nan_to_num(sc.transform(Dfill)), -5, 5).astype(np.float32)
            for name, fkey, use_d, make in variants:
                parts = ([F[fkey]] if fkey else []) + ([Dz] if use_d else [])
                X = np.hstack(parts)
                t = time.time()
                model = make(seed).fit(X[itr], Ytr)
                roc, pr, n = macro(Yva, model.predict_proba(X[iva]))
                rows.append({"variant": name, "split": kind, "seed": seed, "val_roc": roc, "val_pr": pr,
                             "labels": n, "fit_s": round(time.time() - t, 1)})
                print(f"{kind:8s} s{seed} {name:40s} roc {roc:.4f} pr {pr:.4f} ({rows[-1]['fit_s']}s)", flush=True)
    df = pd.DataFrame(rows); df.to_csv("results/ablation_val.csv", index=False)
    g = df.groupby(["variant", "split"]).agg(roc=("val_roc", "mean"), roc_sd=("val_roc", "std"),
                                             pr=("val_pr", "mean"), pr_sd=("val_pr", "std"), fit_s=("fit_s", "mean"))
    w = g.unstack("split")
    order = [v[0] for v in variants]
    lines = ["| Variant (validation set) | Random ROC | Random PR | Scaffold ROC | Scaffold PR | Fit s |", "|---|---|---|---|---|---|"]
    for v in order:
        r = w.loc[v]
        lines.append(f"| {v} | {r[('roc','random')]:.3f} ± {r[('roc_sd','random')]:.3f} | {r[('pr','random')]:.3f} ± {r[('pr_sd','random')]:.3f} "
                     f"| {r[('roc','scaffold')]:.3f} ± {r[('roc_sd','scaffold')]:.3f} | {r[('pr','scaffold')]:.3f} ± {r[('pr_sd','scaffold')]:.3f} "
                     f"| {r[('fit_s','random')]:.0f} |")
    md = "\n".join(lines) + "\n\nValidation macro metrics, mean ± sd over seeds 0-2. Generated by src/ablate.py.\n"
    open("results/ablation_val.md", "w").write(md); print("\n" + md)
