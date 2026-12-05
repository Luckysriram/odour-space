"""Package the served OpenPOM ensemble and re-derive everything that depends on the served model (phase 6, step 24).
  1. Copy runs/openpom_served_random_s0/m*.pt (src/pom_torch.py --save-models, random_s0 train) to api/models/openpom/.
  2. Score the served 50/50 average (Chemprop + OpenPOM) on random_s0 test, offline and through the API's own
     CombinedPredictor (they must agree), and write api/models/openpom/meta.json.
  3. Re-derive the confidence numbers for the average, as src/confidence.py did for Chemprop:
     - the 'likely' threshold: global, chosen on random_s0 validation to maximise F1 (served models' val predictions);
     - novelty bins: how often confident (>= 0.5) predictions were right, by max Tanimoto to the training set, pooled over
       the test sets of all 6 split/seeds (results/openpom_torch_*_preds.csv + Chemprop predictions cached in runs/confidence/).
     Writes api/confidence.json and results/confidence_combo.md.
Usage: python api/build_openpom_models.py   (then python api/build_search_assets.py)"""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
from score_preds import macro
from confidence import NOVELTY, max_tanimoto, best_threshold, ece

RUN, OUT = ROOT / "runs/openpom_served_random_s0", ROOT / "api/models/openpom"
if __name__ == "__main__":
    paths = sorted(RUN.glob("m*.pt")); assert len(paths) == 5, paths
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.glob("m*.pt"): p.unlink()
    for p in paths: shutil.copy(p, OUT / p.name)
    split = lambda kind, seed, part: pd.read_csv(ROOT / f"data/splits/{kind}_s{seed}_{part}.csv")
    va, te = split("random", 0, "val"), split("random", 0, "test"); labels = [c for c in te.columns if c != "smiles"]
    cache = np.load(ROOT / "runs/confidence/random_s0.npz")
    pom_val = np.mean([np.load(RUN / f"m{k}_val_preds.npy") for k in range(5)], 0)
    pom_test = np.mean([np.load(RUN / f"m{k}_test_preds.npy") for k in range(5)], 0)
    P_val, P_test = (cache["P_val"].mean(1) + pom_val) / 2, (cache["P_test"].mean(1) + pom_test) / 2
    roc, pr, _ = macro(te[labels].values, P_test)
    pom_roc, pom_pr, _ = macro(te[labels].values, pom_test)
    # the API's own predictor must reproduce the offline average
    from api.chemprop_predictor import ChempropPredictor
    from api.combined_predictor import CombinedPredictor
    api = CombinedPredictor(ChempropPredictor(ROOT / "api/models/chemprop", ROOT / "api/chemprop_assets.npz"), OUT)
    mine = np.concatenate([api.predict_many(list(te.smiles[i:i + 64])) for i in range(0, len(te), 64)])
    diff = float(np.abs(mine - P_test).max())
    print(f"served average on random_s0 test: ROC {roc:.4f} PR {pr:.4f} (OpenPOM half alone {pom_roc:.4f} / {pom_pr:.4f}); "
          f"max |API - offline| = {diff:.2e}")
    assert diff < 1e-4, "API predictions don't match the offline average"
    metrics = f"random_s0 test: ROC-AUC {roc:.3f}, PR-AUC {pr:.3f} (492 molecules)"
    json.dump({"metrics": metrics, "test_roc": roc, "test_pr": pr, "openpom_alone_test_roc": pom_roc, "openpom_alone_test_pr": pom_pr,
               "members": [p.name for p in paths], "api_vs_offline_max_diff": diff}, open(OUT / "meta.json", "w"), indent=2)
    # threshold on validation
    keep = [j for j in range(len(labels)) if va[labels].values[:, j].sum() > 0]
    thr = best_threshold(va[labels].values[:, keep].ravel(), P_val[:, keep].ravel())
    # novelty bins, pooled over all 6 split/seeds' test sets
    pooled = []
    for kind in ("random", "scaffold"):
        for seed in (0, 1, 2):
            tr, t = split(kind, seed, "train"), split(kind, seed, "test")
            po = pd.read_csv(ROOT / f"results/openpom_torch_{kind}_s{seed}_preds.csv"); assert (po.smiles.values == t.smiles.values).all()
            P = (np.load(ROOT / f"runs/confidence/{kind}_s{seed}.npz")["P_test"].mean(1) + po[labels].values) / 2
            pooled += [(kind, s, y, p) for s, y, p in zip(max_tanimoto(t.smiles, tr.smiles), t[labels].values, P)]
    nov = []
    for lo, hi, level in NOVELTY:
        sel = [(k, y, p) for k, s, y, p in pooled if lo <= s < hi]
        Y = np.stack([y for _, y, _ in sel]); P = np.stack([p for _, _, p in sel]); c = P >= 0.5
        nov.append({"level": level, "tanimoto_from": lo, "tanimoto_to": min(hi, 1.0), "molecules": len(sel),
                    "scaffold_share": round(float(np.mean([k == "scaffold" for k, _, _ in sel])), 2), "confident_predictions": int(c.sum()),
                    "mean_predicted": round(float(P[c].mean()), 3), "observed": round(float(Y[c].mean()), 3), "ece": round(ece(Y, P), 4)})
    conf = json.load(open(ROOT / "api/confidence.json"))
    conf.update({"threshold": round(thr, 3), "novelty": nov, "model": "chemprop+openpom-avg-v1",
                 "threshold_note": "chosen on the served models' random_s0 validation predictions to maximise F1 over all labels (api/build_openpom_models.py)"})
    json.dump(conf, open(ROOT / "api/confidence.json", "w"))
    md = ["# Confidence numbers for the served 50/50 average (phase 6, step 24)", "",
          f"Served average on random_s0 test: ROC-AUC {roc:.4f}, PR-AUC {pr:.4f}; its OpenPOM half alone {pom_roc:.4f} / {pom_pr:.4f}.", "",
          f"'Likely' threshold (chosen on random_s0 validation, F1 over all labels): {thr:.2f}.", "",
          "Confident predictions (≥ 0.5) by max Tanimoto to the training set, test sets of all 6 split/seeds pooled:", "",
          pd.DataFrame(nov).to_markdown(index=False), ""]
    open(ROOT / "results/confidence_combo.md", "w").write("\n".join(md)); print("\n".join(md))
