"""Phase 6, step 24: does averaging OpenPOM (rebuilt) with the served tuned Chemprop help?
Fixed in advance, nothing tuned on test: an equal-weight (50/50) average of the two ensembles' test probabilities.
(OpenPOM's validation predictions weren't kept, so no weight could be chosen on validation.)
Chemprop: chemprop_tuned with descriptor clipping, 5 members (runs/confidence/{split}_s{seed}.npz from src/confidence.py).
Writes results/combo_openpom_chemprop_{split}_s{seed}.json and results/combine_models.md.
Usage: python src/combine_models.py"""
import json, os
import numpy as np, pandas as pd
from baseline import load_split
from score_preds import macro
rows = []
for split in ("random", "scaffold"):
    for seed in (0, 1, 2):
        f = f"results/openpom_torch_{split}_s{seed}_preds.csv"
        if not os.path.exists(f): continue
        (tr, va, te), labels = load_split(split, seed); Y = te[labels].values
        po = pd.read_csv(f); assert (po.smiles.values == te.smiles.values).all()
        pc = np.load(f"runs/confidence/{split}_s{seed}.npz")["P_test"].mean(1)
        P = (po[labels].values + pc) / 2
        roc, pr, n = macro(Y, P)
        json.dump({"model": "combo_openpom_chemprop", "split": split, "seed": seed, "macro_roc_auc": roc, "macro_pr_auc": pr, "labels_scored": n,
                   "note": "50/50 average of openpom_torch and chemprop_tuned_clip test probabilities, fixed in advance (src/combine_models.py)"},
                  open(f"results/combo_openpom_chemprop_{split}_s{seed}.json", "w"), indent=2)
        r = {"split": split, "seed": seed}
        for m in ("chemprop_tuned_clip", "openpom_torch", "chemeleon", "logreg_desc"):
            d = json.load(open(f"results/{m}_{split}_s{seed}.json")); r[m] = f"{d['macro_roc_auc']:.4f} / {d['macro_pr_auc']:.4f}"
        r["50/50 OpenPOM + Chemprop"] = f"{roc:.4f} / {pr:.4f}"; rows.append(r)
t = pd.DataFrame(rows)
md = ["# OpenPOM + Chemprop average (phase 6, step 24)", "", "Test macro ROC-AUC / PR-AUC per split and seed.", "", t.to_markdown(index=False), ""]
open("results/combine_models.md", "w").write("\n".join(md)); print("\n".join(md))
