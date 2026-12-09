"""Phase 7, step 27: blend weights chosen on validation.
Models with validation and test predictions on all 6 split/seeds:
  chemprop   served tuned Chemprop, descriptor inputs clipped (runs/confidence/{split}_s{seed}.npz from src/confidence.py)
  shape      Chemprop + 23 3D shape descriptors (results/chemprop_shape_*; not clipped)
  chemeleon  CheMeleon fine-tuned (results/chemeleon_r2_*)
  openpom    OpenPOM rebuilt (results/openpom_torch_r2_*)
Weighted average of probabilities, weights on a 0.1 grid summing to 1. Objective: validation macro ROC-AUC.
  pooled     one weight vector maximising the mean validation ROC over all 6 split/seeds (what would be served)
  per-run    weights chosen separately for each split/seed (shows how stable the choice is)
Test is scored for: each model alone, the current 50/50 chemprop+openpom, and the validation-chosen blends.
Writes results/blend.md, results/blend_{name}_{split}_s{seed}.json.  Usage: python src/blend.py"""
import itertools, json
import numpy as np, pandas as pd
from baseline import load_split
from score_preds import macro
MODELS = ["chemprop", "shape", "chemeleon", "openpom"]

def load(split, seed):
    (tr, va, te), labels = load_split(split, seed)
    c = np.load(f"runs/confidence/{split}_s{seed}.npz")
    V = {"chemprop": c["P_val"].mean(1)}; T = {"chemprop": c["P_test"].mean(1)}
    for m, f in (("shape", "chemprop_shape"), ("chemeleon", "chemeleon_r2"), ("openpom", "openpom_torch_r2")):
        v = pd.read_csv(f"results/{f}_{split}_s{seed}_val_preds.csv"); t = pd.read_csv(f"results/{f}_{split}_s{seed}_preds.csv")
        assert (v.smiles.values == va.smiles.values).all() and (t.smiles.values == te.smiles.values).all()
        V[m], T[m] = v[labels].values, t[labels].values
    return va[labels].values, te[labels].values, V, T

def grid(k, step=0.1):
    n = round(1 / step)
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n: yield np.array(list(c) + [n - sum(c)]) / n

if __name__ == "__main__":
    runs = {(sp, sd): load(sp, sd) for sp in ("random", "scaffold") for sd in (0, 1, 2)}
    W = list(grid(len(MODELS)))
    val = {}
    for key, (Yv, Yt, V, T) in runs.items():
        for i, w in enumerate(W):
            val[key, i] = macro(Yv, sum(wj * V[m] for wj, m in zip(w, MODELS)))[0]
    pooled_i = max(range(len(W)), key=lambda i: np.mean([val[k, i] for k in runs]))
    w_pooled = W[pooled_i]
    named = {**{f"{m} alone": np.eye(len(MODELS))[j] for j, m in enumerate(MODELS)},
             "50/50 chemprop + openpom (served now)": np.array([.5, 0, 0, .5]),
             "pooled validation-chosen": w_pooled}
    rows = []
    for key, (Yv, Yt, V, T) in runs.items():
        per_i = max(range(len(W)), key=lambda i: val[key, i])
        for name, w in list(named.items()) + [("per-run validation-chosen", W[per_i])]:
            roc, pr, _ = macro(Yt, sum(wj * T[m] for wj, m in zip(w, MODELS)))
            rows.append({"split": key[0], "seed": key[1], "blend": name, "weights": " ".join(f"{m}={x:.1f}" for m, x in zip(MODELS, w) if x > 0),
                         "test_roc": roc, "test_pr": pr})
    r = pd.DataFrame(rows)
    t = r.groupby(["split", "blend"], sort=False)[["test_roc", "test_pr"]].agg(["mean", "std"]).round(4)
    per = r[r.blend == "per-run validation-chosen"][["split", "seed", "weights", "test_roc", "test_pr"]].round(4)
    p = r.pivot_table(index=["split", "seed"], columns="blend", values=["test_roc", "test_pr"])
    gain = pd.DataFrame({"roc vs 50/50": p["test_roc"]["pooled validation-chosen"] - p["test_roc"]["50/50 chemprop + openpom (served now)"],
                         "pr vs 50/50": p["test_pr"]["pooled validation-chosen"] - p["test_pr"]["50/50 chemprop + openpom (served now)"]}).round(4)
    for _, x in r[r.blend == "pooled validation-chosen"].iterrows():
        json.dump({"model": "blend_val", "split": x.split, "seed": int(x.seed), "macro_roc_auc": x.test_roc, "macro_pr_auc": x.test_pr,
                   "note": f"weights chosen on pooled validation: {x.weights} (src/blend.py)"}, open(f"results/blend_val_{x.split}_s{x.seed}.json", "w"), indent=2)
    md = ["# Blend weights chosen on validation (phase 7, step 27)", "",
          f"Pooled validation choice: **{' '.join(f'{m} {x:.1f}' for m, x in zip(MODELS, w_pooled))}** "
          f"(mean validation ROC {np.mean([val[k, pooled_i] for k in runs]):.4f}).", "", "Test, mean ± sd of 3 seeds:", "", t.to_markdown(), "",
          "Pooled-choice gain over the served 50/50, per seed:", "", gain.to_markdown(), "", "Per-run choices:", "", per.to_markdown(index=False), ""]
    open("results/blend.md", "w").write("\n".join(md)); print("\n".join(md))
