"""Phase 4b experiment: can a model use stereo information at all?
Data: Pyrfume Leffingwell (data/external/leffingwell), which keeps stereo in its SMILES (GS-LF, our main set, does not).
5-fold cross-validation grouped by non-stereo SMILES, so all stereoisomers of a molecule land in the same test fold.
Chemprop (tuned graph settings, no RDKit descriptors because those are stereo-blind) trained twice per fold:
  iso   input = isomeric SMILES (Chemprop's atom/bond features encode chiral tags and E/Z)
  flat  input = stereo stripped (what our GS-LF models see)
Evaluation:
  - macro ROC-AUC over all out-of-fold predictions (does stereo help overall?)
  - stereo pairs from src/stereo_pairs.py with different labels: is the correct assignment more likely than the swap?
    For pair (a, b): correct if BCE(p_a, y_a) + BCE(p_b, y_b) < BCE(p_a, y_b) + BCE(p_b, y_a). The flat model always ties.
Resumable: a fold/mode with saved predictions is skipped. Outputs in runs/stereo/ and results/stereo_experiment.md.
Usage: python src/stereo_experiment.py [--epochs 40] [--folds 5]"""
import argparse, os, subprocess
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from score_preds import macro
from stereo_pairs import load_leffingwell

OUT = "runs/stereo"

def bce(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    df, _, labels = load_leffingwell()
    df = df.drop_duplicates("iso").reset_index(drop=True)
    tcols = [l.replace(" ", "_") for l in labels]
    Y = df[labels].values.astype(int)
    keep = Y.sum(0) >= 5  # labels with too few positives make Chemprop's per-task loss/metrics unstable
    labels, tcols, Y = [l for l, k in zip(labels, keep) if k], [t for t, k in zip(tcols, keep) if k], Y[:, keep]
    folds = np.zeros(len(df), dtype=int)
    for k, (_, te) in enumerate(GroupKFold(n_splits=a.folds).split(df, groups=df.flat)): folds[te] = k
    print(f"{len(df)} molecules, {(df.iso != df.flat).sum()} with stereo, {len(labels)} labels with >= 5 positives")

    preds = {}
    for mode in ("iso", "flat"):
        P = np.full(Y.shape, np.nan)
        for k in range(a.folds):
            d = f"{OUT}/{mode}_f{k}"; pf = f"{d}/test_preds.csv"
            if not os.path.exists(pf):
                os.makedirs(d, exist_ok=True)
                tr_idx, te_idx = np.where(folds != k)[0], np.where(folds == k)[0]
                rng = np.random.default_rng(k); va_idx = rng.choice(tr_idx, size=len(tr_idx) // 9, replace=False)
                tr_idx = np.setdiff1d(tr_idx, va_idx)
                for part, idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
                    pd.concat([df.loc[idx, [mode]].rename(columns={mode: "smiles"}).reset_index(drop=True),
                               pd.DataFrame(Y[idx], columns=tcols)], axis=1).to_csv(f"{d}/{part}.csv", index=False)
                subprocess.run(["chemprop", "train", "--data-path", f"{d}/train.csv", f"{d}/val.csv", f"{d}/test.csv",
                                "--task-type", "classification", "--smiles-columns", "smiles", "--target-columns", *tcols,
                                "--epochs", str(a.epochs), "--depth", "5", "--message-hidden-dim", "600", "--dropout", "0.2",
                                "--data-seed", "0", "--pytorch-seed", str(k), "--output-dir", f"{d}/model"],
                               check=True, stdout=subprocess.DEVNULL, stderr=open(f"{d}/train.log", "w"))
                subprocess.run(["chemprop", "predict", "--test-path", f"{d}/test.csv", "--smiles-columns", "smiles",
                                "--model-paths", f"{d}/model", "--preds-path", pf], check=True, capture_output=True)
                print(f"{mode} fold {k} done", flush=True)
            P[folds == k] = pd.read_csv(pf)[tcols].values
        preds[mode] = P

    lines = ["# Stereo experiment (Pyrfume Leffingwell, grouped 5-fold CV)\n",
             f"{len(df)} molecules ({(df.iso != df.flat).sum()} written with stereo), {len(labels)} labels with >= 5 positives. "
             f"Chemprop d5/h600/p0.2, {a.epochs} epochs, one model per fold, no RDKit descriptors.\n",
             "| input | out-of-fold macro ROC-AUC | macro PR-AUC |", "|---|---|---|"]
    for mode in ("iso", "flat"):
        roc, pr, _ = macro(Y, preds[mode]); lines.append(f"| {mode} | {roc:.4f} | {pr:.4f} |")
    pos = {s: i for i, s in enumerate(df.iso)}
    pairs = pd.read_csv("data/stereo_pairs_leffingwell.csv")
    rows = []
    for r in pairs.itertuples():
        i, j = pos.get(r.smiles_a), pos.get(r.smiles_b)
        if i is None or j is None or (Y[i] == Y[j]).all(): continue
        row = {"kind": r.kind, "pair": f"{r.name_a} / {r.name_b}"}
        for mode in ("iso", "flat"):
            p = preds[mode]
            right, swap = bce(p[i], Y[i]) + bce(p[j], Y[j]), bce(p[i], Y[j]) + bce(p[j], Y[i])
            row[mode] = 1.0 if right < swap - 1e-9 else 0.5 if abs(right - swap) <= 1e-9 else 0.0
            row[f"{mode}_margin"] = swap - right
        rows.append(row)
    R = pd.DataFrame(rows)
    lines += ["\nStereo pairs whose labels differ (after dropping rare labels): is the correct assignment more likely than the swap? "
              "1 = right, 0 = wrong, 0.5 = tie (the flat model always ties).\n",
              "| kind | pairs | iso right | iso wrong | flat |", "|---|---|---|---|---|"]
    for kind, g in R.groupby("kind"):
        lines.append(f"| {kind} | {len(g)} | {(g.iso == 1).sum()} | {(g.iso == 0).sum()} | all ties |")
    from scipy.stats import binomtest
    w, l = int((R.iso == 1).sum()), int((R.iso == 0).sum())
    lines.append(f"\nAll pairs: iso model right on {w}, wrong on {l} (sign test p = {binomtest(w, w + l).pvalue:.2g}).\n")
    lines += ["| pair | kind | iso right? | margin (nats) |", "|---|---|---|---|"]
    lines += [f"| {r.pair} | {r.kind} | {'yes' if r.iso == 1 else 'tie' if r.iso == 0.5 else 'no'} | {r.iso_margin:+.2f} |" for r in R.itertuples()]
    open("results/stereo_experiment.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:12])); print("saved results/stereo_experiment.md")
