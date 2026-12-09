"""Package the four-model blend for the API (phase 7, step 27) and re-derive everything that depends on the served model.
  1. Copy the served Chemprop + shape members (runs/served_shape_random_s0) to api/models/chemprop_shape/ with the
     training-set shape medians (for molecules whose conformers fail), and the served CheMeleon members
     (runs/served_chemeleon_random_s0) to api/models/chemeleon/ in float16 (checked against float32).
  2. Offline blend on random_s0 val/test with the validation-chosen weights (src/blend.py), from each part's own
     predictions; one Platt map fitted on validation (keeps rankings, so ROC/PR are unchanged; asserted).
  3. The API's BlendPredictor must reproduce the offline blend on random_s0 test.
  4. Confidence numbers for the blend: 'likely' threshold on validation; novelty bins pooled over the test sets of all
     6 split/seeds (blend of the evaluated runs: runs/confidence, chemprop_shape, chemeleon_r2, openpom_torch_r2).
Writes api/models/blend.json, api/confidence.json, results/confidence_blend.md.
Usage: python api/build_blend.py   (then python api/build_search_assets.py)"""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
from score_preds import macro
from confidence import NOVELTY, max_tanimoto, best_threshold, ece

WEIGHTS = {"chemprop": 0.1, "shape": 0.3, "chemeleon": 0.5, "openpom": 0.1}   # results/blend.md, pooled validation choice
M = ROOT / "api/models"

def platt_fit(P, Y):
    from scipy.optimize import minimize
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    f = lambda P, ab: 1 / (1 + np.exp(-(ab[0] * lg(P) + ab[1])))
    y = Y.ravel(); x = P.ravel()
    ab = minimize(lambda ab: -np.mean(y * np.log(f(x, ab) + 1e-9) + (1 - y) * np.log(1 - f(x, ab) + 1e-9)), [1.0, 0.0], method="Nelder-Mead").x
    return ab, f

if __name__ == "__main__":
    split = lambda kind, seed, part: pd.read_csv(ROOT / f"data/splits/{kind}_s{seed}_{part}.csv")
    va, te, tr = split("random", 0, "val"), split("random", 0, "test"), split("random", 0, "train")
    labels = [c for c in te.columns if c != "smiles"]
    # 1. package
    for d in ("chemprop_shape", "chemeleon"): (M / d).mkdir(parents=True, exist_ok=True); [p.unlink() for p in (M / d).glob("*.pt")]
    shape_paths = sorted((ROOT / "runs/served_shape_random_s0").glob("m*/model_0/best.pt")); assert len(shape_paths) == 5, shape_paths
    for k, p in enumerate(shape_paths): shutil.copy(p, M / f"chemprop_shape/model_{k}.pt")
    S = np.load(ROOT / "data/shape3d.npz"); pos = {s: i for i, s in enumerate(S["smiles"])}
    med = np.nanmedian(S["shape"][[pos[s] for s in tr.smiles]], 0)
    json.dump({"shape_train_median": med.tolist(), "shape_names": [str(n) for n in S["shape_names"]], "x_d_order": "23 shape, then 217 RDKit 2D"},
              open(M / "chemprop_shape/meta.json", "w"), indent=1)
    chem_paths = sorted((ROOT / "runs/served_chemeleon_random_s0").glob("m*/model_0/best.pt")); assert len(chem_paths) == 5, chem_paths
    for k, p in enumerate(chem_paths):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ck["state_dict"] = {n: (t.half() if t.is_floating_point() else t) for n, t in ck["state_dict"].items()}
        torch.save(ck, M / f"chemeleon/model_{k}.pt")
    # 2. offline blend from each part's own predictions
    cache = np.load(ROOT / "runs/confidence/random_s0.npz")
    rd = lambda f: pd.read_csv(ROOT / f)[labels].values
    pv = {"chemprop": cache["P_val"].mean(1), "shape": rd("results/served_shape_random_s0_val_preds.csv"),
          "chemeleon": rd("results/served_chemeleon_random_s0_val_preds.csv"),
          "openpom": np.mean([np.load(ROOT / f"runs/openpom_served_random_s0/m{k}_val_preds.npy") for k in range(5)], 0)}
    pt = {"chemprop": cache["P_test"].mean(1), "shape": rd("results/served_shape_random_s0_preds.csv"),
          "chemeleon": rd("results/served_chemeleon_random_s0_preds.csv"),
          "openpom": np.mean([np.load(ROOT / f"runs/openpom_served_random_s0/m{k}_test_preds.npy") for k in range(5)], 0)}
    raw_v = sum(WEIGHTS[k] * pv[k] for k in WEIGHTS); raw_t = sum(WEIGHTS[k] * pt[k] for k in WEIGHTS)
    (a_, b_), platt = platt_fit(raw_v, va[labels].values)
    P_val, P_test = platt(raw_v, (a_, b_)), platt(raw_t, (a_, b_))
    roc, pr, _ = macro(te[labels].values, P_test); rr, rp, _ = macro(te[labels].values, raw_t)
    assert abs(roc - rr) < 1e-9 and abs(pr - rp) < 1e-9
    parts = {k: macro(te[labels].values, v)[:2] for k, v in pt.items()}
    calib = {"a": float(a_), "b": float(b_), "test_ece_before": ece(te[labels].values, raw_t), "test_ece_after": ece(te[labels].values, P_test),
             "test_mean_p_before": float(raw_t.mean()), "test_mean_p_after": float(P_test.mean()), "label_rate": float(te[labels].values.mean())}
    metrics = f"random_s0 test: ROC-AUC {roc:.3f}, PR-AUC {pr:.3f} (492 molecules)"
    json.dump({"weights": WEIGHTS, "calibration": {"a": float(a_), "b": float(b_)}, "metrics": metrics}, open(M / "blend.json", "w"), indent=2)
    # 3. the API must reproduce it
    from api.chemprop_predictor import ChempropPredictor
    from api.blend_predictor import BlendPredictor
    api = BlendPredictor(ChempropPredictor(M / "chemprop", ROOT / "api/chemprop_assets.npz"), M)
    got = {k: [] for k in WEIGHTS}
    for i in range(0, len(te), 64):
        for k, v in api.predict_parts(list(te.smiles[i:i + 64])).items(): got[k].append(v)
    diffs = {k: float(np.abs(np.concatenate(got[k]) - pt[k]).max()) for k in WEIGHTS}
    mine = platt(sum(WEIGHTS[k] * np.concatenate(got[k]) for k in WEIGHTS), (a_, b_))
    diffs["blend"] = float(np.abs(mine - P_test).max())
    print("served parts on random_s0 test:", {k: tuple(round(x, 4) for x in v) for k, v in parts.items()})
    print(f"served blend: ROC {roc:.4f} PR {pr:.4f}; calibration {calib}")
    print("max |API - offline| per part:", diffs)
    assert diffs["chemprop"] < 1e-4 and diffs["openpom"] < 1e-4 and diffs["shape"] < 1e-3 and diffs["chemeleon"] < 5e-3 and diffs["blend"] < 5e-3, diffs
    json.dump({"weights": WEIGHTS, "calibration": {"a": float(a_), "b": float(b_)}, "metrics": metrics, "test_roc": roc, "test_pr": pr,
               "parts_test": parts, "calibration_check": calib, "api_vs_offline_max_diff": diffs}, open(M / "blend.json", "w"), indent=2)
    # 4. confidence numbers
    keep = [j for j in range(len(labels)) if va[labels].values[:, j].sum() > 0]
    thr = best_threshold(va[labels].values[:, keep].ravel(), P_val[:, keep].ravel())
    pooled = []
    for kind in ("random", "scaffold"):
        for seed in (0, 1, 2):
            trs, t = split(kind, seed, "train"), split(kind, seed, "test")
            P = WEIGHTS["chemprop"] * np.load(ROOT / f"runs/confidence/{kind}_s{seed}.npz")["P_test"].mean(1)
            for k, f in (("shape", "chemprop_shape"), ("chemeleon", "chemeleon_r2"), ("openpom", "openpom_torch_r2")):
                d = pd.read_csv(ROOT / f"results/{f}_{kind}_s{seed}_preds.csv"); assert (d.smiles.values == t.smiles.values).all(); P = P + WEIGHTS[k] * d[labels].values
            P = platt(P, (a_, b_))
            pooled += [(kind, s, y, p) for s, y, p in zip(max_tanimoto(t.smiles, trs.smiles), t[labels].values, P)]
    nov = []
    for lo, hi, level in NOVELTY:
        sel = [(k, y, p) for k, s, y, p in pooled if lo <= s < hi]
        Y = np.stack([y for _, y, _ in sel]); P = np.stack([p for _, _, p in sel]); c = P >= 0.5
        nov.append({"level": level, "tanimoto_from": lo, "tanimoto_to": min(hi, 1.0), "molecules": len(sel),
                    "scaffold_share": round(float(np.mean([k == "scaffold" for k, _, _ in sel])), 2), "confident_predictions": int(c.sum()),
                    "mean_predicted": round(float(P[c].mean()), 3), "observed": round(float(Y[c].mean()), 3), "ece": round(ece(Y, P), 4)})
    conf = json.load(open(ROOT / "api/confidence.json"))
    conf.update({"threshold": round(thr, 3), "novelty": nov, "model": "blend4-v1",
                 "threshold_note": "chosen on the served blend's random_s0 validation predictions to maximise F1 over all labels (api/build_blend.py)"})
    json.dump(conf, open(ROOT / "api/confidence.json", "w"))
    md = ["# Served four-model blend (phase 7, step 27)", "",
          f"Weights (chosen on validation, results/blend.md): {WEIGHTS}. Served blend on random_s0 test: ROC-AUC {roc:.4f}, PR-AUC {pr:.4f}.", "",
          "Parts alone on random_s0 test (ROC, PR): " + ", ".join(f"{k} {v[0]:.4f} / {v[1]:.4f}" for k, v in parts.items()) + ".", "",
          f"Platt map on validation: a = {a_:.3f}, b = {b_:.3f}; mean probability {calib['test_mean_p_before']:.3f} -> {calib['test_mean_p_after']:.3f} "
          f"(label rate {calib['label_rate']:.3f}); ECE {calib['test_ece_before']:.4f} -> {calib['test_ece_after']:.4f}.", "",
          f"API vs offline, max difference per part: {', '.join(f'{k} {v:.1e}' for k, v in diffs.items())} (CheMeleon stored in float16).", "",
          f"'Likely' threshold (validation F1): {thr:.2f}.", "", "Confident predictions (≥ 0.5) by max Tanimoto to the training set, test sets of all 6 split/seeds pooled:", "",
          pd.DataFrame(nov).to_markdown(index=False), ""]
    open(ROOT / "results/confidence_blend.md", "w").write("\n".join(md)); print("\n".join(md))
