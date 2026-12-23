"""Phase 8. Run from the repository root with python src/phase8.py."""
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from baseline import featurize
from blend import grid
from score_preds import macro
from masked_labels import build_mask, macro_masked
from vocab_labels import flat

OUT = Path("results/phase8")
DATA = Path("data/external")


def catalog():
    with np.load("api/chemprop_assets.npz") as a:
        return pd.DataFrame(a["true"], columns=a["labels"], index=pd.Index(a["smiles"], name="smiles"))


def assign_folds(smiles, n=5, seed=8):
    """Balance whole ring scaffolds by size. The empty scaffold stays in training."""
    if n < 3 or len(set(smiles)) != len(smiles):
        raise ValueError("Need unique molecules and at least three folds")
    groups = pd.Series([MurckoScaffoldSmiles(smiles=s) for s in smiles], index=smiles)
    sizes = groups[groups != ""].value_counts().sort_index()
    if len(sizes) < n:
        raise ValueError("Too few ring scaffolds")
    rng = np.random.default_rng(seed)
    loads = np.zeros(n, int)
    assigned = {"": -1}
    for key in sorted(rng.permutation(sizes.index), key=lambda k: -sizes[k]):
        fold = int(rng.choice(np.flatnonzero(loads == loads.min())))
        assigned[key] = fold
        loads[fold] += sizes[key]
    return groups.map(assigned).to_numpy()


def partitions(folds, i):
    n = int(folds.max()) + 1
    test = folds == i
    val = folds == (i + 1) % n
    return ~(val | test), val, test


def sources(smiles):
    gs = pd.read_csv(DATA / "goodscents/stimuli.csv").merge(
        pd.read_csv(DATA / "goodscents/molecules.csv"), on="CID")
    gs = gs[gs.Stimulus.isin(pd.read_csv(DATA / "goodscents/behavior.csv").Stimulus)]
    lf = pd.read_csv(DATA / "leffingwell/stimuli.csv")
    return pd.DataFrame({"smiles": smiles, "in_gs": smiles.isin(set(gs.IsomericSMILES.map(flat))),
                         "in_lf": smiles.isin(set(lf.IsomericSMILES.map(flat)))})


def calibration(y, p, labels, mask):
    if y.shape != p.shape or mask.shape != y.shape or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid prediction matrix or mask")
    rows = []
    for j, label in enumerate(labels):
        a, b = y[mask[:, j], j].astype(float), p[mask[:, j], j].astype(float)
        if not len(a):
            rows.append(dict(label=label, n=0, positives=0))
            continue
        bins = np.minimum((10 * b).astype(int), 9)
        ece = np.abs(np.bincount(bins, weights=b-a)).sum() / len(a)
        rows.append(dict(label=label, n=len(a), positives=int(a.sum()), observed=a.mean(),
                         predicted=b.mean(), bias=b.mean()-a.mean(), brier=np.mean((b-a)**2), ece=ece))
    return pd.DataFrame(rows)


def choose_weights(y_val, validation):
    """Only this fold's validation labels and probabilities enter model selection."""
    if any(p.shape != y_val.shape or not np.all((p >= 0) & (p <= 1)) for p in validation):
        raise ValueError("Invalid validation predictions")
    if not np.any((y_val.sum(0) > 0) & (y_val.sum(0) < len(y_val))):
        raise ValueError("No variable validation label")
    return max(grid(len(validation)), key=lambda w: macro(
        y_val, sum(weight * p for weight, p in zip(w, validation)))[0])


def benchmark(df, mask):
    folds = assign_folds(df.index)
    manifest = OUT / "folds.csv"
    proposed = pd.Series(folds, index=df.index, name="test_fold")
    if manifest.exists():
        if not proposed.equals(pd.read_csv(manifest, index_col="smiles").test_fold):
            raise ValueError("Fold assignments changed. Use a new benchmark version.")
    else:
        proposed.to_csv(manifest, mode="x")
    features = [csr_matrix(featurize(df.index, radius=r)) for r in (2, 3)]
    y = df.to_numpy()
    pred = np.full(y.shape, np.nan)
    rows, blends = [], []
    split_dir = Path("data/splits/phase8")
    split_dir.mkdir(exist_ok=True, parents=True)
    for i in range(5):
        tr, va, te = partitions(folds, i)
        for part, ids in zip(("train", "val", "test"), (tr, va, te)):
            df.loc[ids].to_csv(split_dir / f"scaffold_s{i}_{part}.csv", lineterminator="\n")
        models = [OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=2000)).fit(x[tr], y[tr])
                  for x in features]
        weights = choose_weights(y[va], [m.predict_proba(x[va]) for m, x in zip(models, features)])
        test = [m.predict_proba(x[te]) for m, x in zip(models, features)]
        pred[te] = test[0]
        mixed = sum(w * p for w, p in zip(weights, test))
        roc, ap, k = macro(y[te], mixed)
        blends.append(dict(fold=i, radius2=weights[0], radius3=weights[1], labels=k,
                           roc=roc, average_precision=ap))
        for name, keep in [("recorded", np.ones_like(mask, bool)), ("masked", mask)]:
            roc, ap, k = macro_masked(y[te], pred[te], keep[te])
            rows.append(dict(fold=i, train=tr.sum(), val=va.sum(), test=te.sum(), scoring=name,
                             labels=k, roc=roc, average_precision=ap))
    ring = folds >= 0
    calibration(y[ring], pred[ring], df.columns, mask[ring]).to_csv(OUT / "baseline_calibration.csv", index=False)
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "baseline.csv", index=False)
    pd.DataFrame(blends).to_csv(OUT / "morgan_blend.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = catalog()
    sources(df.index).to_csv(DATA / "molecule_sources.csv", index=False)
    mask = build_mask(df.index, df.columns, df.to_numpy())
    print("Unknown entries", (~mask).sum())
    benchmark(df, mask)
