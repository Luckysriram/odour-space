"""Phase 6, step 24b: one fine-tuned CheMeleon model vs one tuned-Chemprop model, same splits, test set.
Chemprop single-model scores are the mean over its 5 ensemble members scored one at a time (descriptor inputs clipped,
as served; predictions cached by src/confidence.py in runs/confidence/). Writes results/pretrained_single.md.
Usage: python src/compare_single.py"""
import json, os
import numpy as np, pandas as pd
from baseline import load_split
from score_preds import macro
rows = []
for split in ("random", "scaffold"):
    for seed in (0, 1, 2):
        (tr, va, te), labels = load_split(split, seed); Y = te[labels].values
        c = np.load(f"runs/confidence/{split}_s{seed}.npz")["P_test"]
        m = [macro(Y, c[:, k])[:2] for k in range(c.shape[1])]
        rows.append({"split": split, "seed": seed, "model": "Chemprop tuned + descriptors, one member (mean of 5)",
                     "roc": np.mean([x[0] for x in m]), "pr": np.mean([x[1] for x in m])})
        for name, f in (("CheMeleon fine-tuned, one model", f"results/chemeleon_single_{split}_s{seed}.json"),
                        ("logreg_desc (baseline)", f"results/logreg_desc_{split}_s{seed}.json"),
                        ("Chemprop tuned + descriptors, 5-member ensemble, clipped", f"results/chemprop_tuned_clip_{split}_s{seed}.json")):
            if os.path.exists(f):
                d = json.load(open(f)); rows.append({"split": split, "seed": seed, "model": name, "roc": d["macro_roc_auc"], "pr": d["macro_pr_auc"]})
r = pd.DataFrame(rows)
t = r.groupby(["split", "model"], sort=False).agg(seeds=("seed", "size"), roc=("roc", "mean"), roc_sd=("roc", "std"), pr=("pr", "mean")).round(4)
md = ["# Pretrained foundation model, single model (phase 6, step 24b)", "", t.to_markdown(), ""]
open("results/pretrained_single.md", "w").write("\n".join(md)); print("\n".join(md))
