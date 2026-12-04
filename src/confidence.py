"""Phase 6, step 20: how far can the tuned Chemprop ensemble's probabilities be trusted?
  A. Calibration: reliability (pooled over labels) on test; temperature scaling fitted on validation only.
  B. Confidence signals per molecule, tested against how well that molecule's labels are ranked (per-molecule AP):
     ensemble spread, max Tanimoto similarity to the training set, cosine to the nearest training molecule in the
     learned embedding.
  C. Decision thresholds: one global vs one per label, chosen on validation (F1), scored on test.
  D. Calibration by novelty: how often confident predictions are right, binned by max Tanimoto to the training set
     (pooled over both splits and all seeds). These bins drive the API's novelty warning (api/build_confidence.py).
Per-member predictions are cached in runs/confidence/ (recomputed only when missing).
Writes results/confidence.md, results/confidence.json and results/reliability.png.
Usage: python src/confidence.py   (needs runs/chemprop_tuned_{split}_s{seed}/m*/model_0/best.pt)"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, f1_score
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from baseline import load_split
from score_preds import macro
RDLogger.DisableLog("rdApp.*")
CACHE = Path("runs/confidence"); CACHE.mkdir(parents=True, exist_ok=True)
EPS = 1e-6
NOVELTY = [(0.0, 0.5, "unlike the training data"), (0.5, 0.7, "somewhat similar"), (0.7, 1.01, "close to the training data")]

def member_outputs(split, seed, parts):
    """Per-member probabilities for val and test, and member-0 embeddings (FFN layer 1) for train/val/test."""
    f = CACHE / f"{split}_s{seed}.npz"
    if f.exists(): return dict(np.load(f))
    from chemprop.data import MoleculeDatapoint, MoleculeDataset, collate_batch
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from chemprop.featurizers.molecule import RDKit2DFeaturizer
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from api.chemprop_predictor import load_models  # descriptor clipping, as served
    paths = sorted(Path(f"runs/chemprop_tuned_{split}_s{seed}").glob("m*/model_0/best.pt"))
    assert len(paths) == 5, paths
    models = load_models(paths)
    graph, desc = SimpleMoleculeMolGraphFeaturizer(), RDKit2DFeaturizer()
    def batches(smiles, n=256):
        for i in range(0, len(smiles), n):
            dps = [MoleculeDatapoint(mol=(m := Chem.MolFromSmiles(s)), x_d=np.asarray(desc(m), dtype=np.float32)) for s in smiles[i:i + n]]
            ds = MoleculeDataset(dps, featurizer=graph); b = collate_batch([ds[j] for j in range(len(ds))])
            yield b.bmg, b.V_d, b.X_d
    out = {}
    with torch.no_grad():
        for name, df in zip(("train", "val", "test"), parts):
            emb, probs = [], []
            for bmg, V, X in batches(list(df.smiles)):
                emb.append(models[0].encoding(bmg, V, X, i=1).numpy())
                if name != "train": probs.append(np.stack([m(bmg, V, X).numpy() for m in models], 1))  # (n, 5, labels)
            out[f"emb_{name}"] = np.concatenate(emb)
            if name != "train": out[f"P_{name}"] = np.concatenate(probs)
    np.savez_compressed(f, **out)
    return out

def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))
def temp(P, T): return 1 / (1 + np.exp(-logit(P) / T))
def nll(Y, P): P = np.clip(P, EPS, 1 - EPS); return float(-(Y * np.log(P) + (1 - Y) * np.log(1 - P)).mean())

def ece(Y, P, bins=10):
    """Expected calibration error, pooled over every (molecule, label); equal-width bins."""
    y, p = Y.ravel(), P.ravel(); b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))

def reliability(Y, P, bins=10):
    y, p = Y.ravel(), P.ravel(); b = np.minimum((p * bins).astype(int), bins - 1)
    return [(float(p[b == k].mean()), float(y[b == k].mean()), int((b == k).sum())) for k in range(bins) if (b == k).any()]

def max_tanimoto(query, ref):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    R = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in ref]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(s)), R)) for s in query])

def max_cosine(Q, R):
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True); R = R / np.linalg.norm(R, axis=1, keepdims=True)
    return (Q @ R.T).max(1)

def per_mol_ap(Y, P):
    return np.array([average_precision_score(y, p) for y, p in zip(Y, P)])

def best_threshold(y, p, grid=np.linspace(0.05, 0.95, 91)):
    return float(grid[np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid])])

if __name__ == "__main__":
    rows_cal, rows_sig, rows_thr, curves, quart, pooled, api_thr = [], [], [], {}, [], [], {}
    for split in ("random", "scaffold"):
        for seed in (0, 1, 2):
            parts, labels = load_split(split, seed); tr, va, te = parts
            o = member_outputs(split, seed, parts)
            Yv, Yt = va[labels].values, te[labels].values
            Pv, Pt = o["P_val"].mean(1), o["P_test"].mean(1)
            # A. calibration
            T = minimize_scalar(lambda t: nll(Yv, temp(Pv, t)), bounds=(0.2, 5), method="bounded").x
            Pt_T = temp(Pt, T)
            rows_cal.append({"split": split, "seed": seed, "T": round(T, 3), "ece_raw": ece(Yt, Pt), "ece_temp": ece(Yt, Pt_T),
                             "nll_raw": nll(Yt, Pt), "nll_temp": nll(Yt, Pt_T), "macro_roc": macro(Yt, Pt)[0]})
            if seed == 0: curves[split] = {"raw": reliability(Yt, Pt), "temp": reliability(Yt, Pt_T)}
            # B. confidence signals vs per-molecule quality
            ap = per_mol_ap(Yt, Pt)
            sig = {"ensemble_spread": -o["P_test"].std(1).mean(1),   # negated: higher = more confident for every signal
                   "max_tanimoto_to_train": max_tanimoto(te.smiles, tr.smiles),
                   "max_cosine_to_train_embedding": max_cosine(o["emb_test"], o["emb_train"]),
                   "max_predicted_probability": Pt.max(1)}
            for name, s in sig.items():
                q = pd.qcut(s, 4, labels=False, duplicates="drop")
                rows_sig.append({"split": split, "seed": seed, "signal": name, "spearman_vs_AP": spearmanr(s, ap)[0],
                                 "AP_least_confident_quarter": ap[q == q.min()].mean(), "AP_most_confident_quarter": ap[q == q.max()].mean()})
            tan = sig["max_tanimoto_to_train"]
            pooled += [(split, t, y, p) for t, y, p in zip(tan, Yt, Pt)]
            for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .7), (.7, 1.01)):
                m = (tan >= lo) & (tan < hi)
                quart.append({"split": split, "seed": seed, "tanimoto_bin": f"{lo:.1f}–{min(hi, 1):.1f}", "n": int(m.sum()), "AP": ap[m].mean() if m.any() else np.nan})
            # C. thresholds (on temperature-scaled probabilities)
            Pv_T = temp(Pv, T)
            keep = [j for j in range(len(labels)) if Yt[:, j].sum() > 0 and Yv[:, j].sum() > 0]
            g = best_threshold(Yv[:, keep].ravel(), Pv_T[:, keep].ravel())
            per = np.array([best_threshold(Yv[:, j], Pv_T[:, j]) for j in range(len(labels))])
            for name, th in (("fixed 0.5", np.full(len(labels), .5)), (f"global (val-chosen)", np.full(len(labels), g)), ("per label (val-chosen)", per)):
                B = Pt_T >= th
                rows_thr.append({"split": split, "seed": seed, "rule": name, "threshold": round(g, 2) if "global" in name else None,
                                 "macro_F1": f1_score(Yt[:, keep], B[:, keep], average="macro", zero_division=0),
                                 "micro_F1": f1_score(Yt[:, keep], B[:, keep], average="micro", zero_division=0),
                                 "labels_per_mol": B.sum(1).mean()})
            api_thr[f"{split}_s{seed}"] = best_threshold(Yv[:, keep].ravel(), Pv[:, keep].ravel())  # on raw ensemble means (the API applies no temperature)
            print(split, seed, rows_cal[-1], flush=True)

    cal, sg, th, qt = map(pd.DataFrame, (rows_cal, rows_sig, rows_thr, quart))
    nov = []
    for lo, hi, level in NOVELTY:
        sel = [(y, p) for sp, t, y, p in pooled if lo <= t < hi]
        Y, P = np.stack([a[0] for a in sel]), np.stack([a[1] for a in sel]); c = P >= 0.5
        nov.append({"level": level, "tanimoto_from": lo, "tanimoto_to": min(hi, 1.0), "molecules": len(sel),
                    "scaffold_share": round(np.mean([sp == "scaffold" for sp, t, _, _ in pooled if lo <= t < hi]), 2),
                    "confident_predictions": int(c.sum()), "mean_predicted": round(float(P[c].mean()), 3), "observed": round(float(Y[c].mean()), 3),
                    "ece": round(ece(Y, P), 4)})
    nov = pd.DataFrame(nov)
    mean = lambda d, k: d.groupby(k, sort=False).mean(numeric_only=True).drop(columns="seed").round(4)
    # reliability plot (seed 0)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, split in zip(axs, ("random", "scaffold")):
        ax.plot([0, 1], [0, 1], color="#bbb", lw=1, label="perfect")
        for k, c in (("raw", "#257de0"), ("temp", "#f47230")):
            x, y, _ = zip(*curves[split][k]); ax.plot(x, y, "o-", color=c, lw=2, ms=6, label={"raw": "ensemble mean", "temp": "temperature-scaled"}[k])
        ax.set_title(f"{split} split, seed 0 (test)"); ax.set_xlabel("predicted probability"); ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("observed frequency"); axs[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig("results/reliability.png", dpi=150)
    md = ["# Confidence (phase 6, step 20)", "", "Tuned Chemprop ensemble (5 members, descriptor inputs clipped to ±5 SD as served), 3 seeds per split. Everything fitted on validation, reported on test.", "",
          "## A. Calibration (pooled over all molecule × label pairs)", "", cal.to_markdown(index=False, floatfmt=".4f"), "",
          "Reliability curves: `results/reliability.png`.", "",
          "## B. Which signal predicts a bad prediction?", "",
          "Per-molecule quality = average precision of that molecule's true labels among its 138 predictions. Mean over seeds.", "",
          mean(sg, ["split", "signal"]).to_markdown(), "",
          "Per-molecule AP by max Tanimoto similarity to the training set:", "", mean(qt, ["split", "tanimoto_bin"]).to_markdown(), "",
          "## C. Turning probabilities into yes/no", "", mean(th, ["split", "rule"]).to_markdown(), "",
          "## D. Calibration by novelty (both splits, all seeds pooled)", "",
          "Confident predictions = probability ≥ 0.5. 'Observed' = how often the label is really there.", "", nov.to_markdown(index=False), ""]
    open("results/confidence.md", "w").write("\n".join(md))
    json.dump({"novelty": nov.to_dict("records"), "api_threshold": api_thr, "calibration": rows_cal, "signals": rows_sig, "tanimoto_bins": quart, "thresholds": rows_thr, "reliability_s0": curves},
              open("results/confidence.json", "w"), indent=1, default=float)
    print("\n".join(md))
