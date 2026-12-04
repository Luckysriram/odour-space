"""Phase 3 step 2: small Chemprop hyperparameter grid, scored on VALIDATION only.
The validation file is also passed as Chemprop's "test" file, so the real test set is never read.
Appends to results/sweep_chemprop_val.csv (skips configs already there) and prints a summary.
Usage: python src/sweep_chemprop.py [--splits random_s0 scaffold_s0] [--epochs 60]"""
import argparse, itertools, os, subprocess, time
import pandas as pd
from score_preds import macro

GRID = {"depth": [3, 5], "message_hidden_dim": [300, 600], "dropout": [0.0, 0.2]}
OUT = "results/sweep_chemprop_val.csv"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["random_s0", "scaffold_s0"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--depth", type=int, nargs="+"); ap.add_argument("--hidden", type=int, nargs="+")
    ap.add_argument("--dropout", type=float, nargs="+")
    ap.add_argument("--featurizer", default="none", help="chemprop --molecule-featurizers value, e.g. rdkit_2d")
    ap.add_argument("--out", default=OUT); a = ap.parse_args(); OUT = a.out
    for k, v in (("depth", a.depth), ("message_hidden_dim", a.hidden), ("dropout", a.dropout)):
        if v: GRID[k] = v
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    for sp in a.splits:
        P = f"data/splits/{sp}"; va = pd.read_csv(f"{P}_val.csv"); labels = [c for c in va.columns if c != "smiles"]
        for depth, hid, drop in itertools.product(*GRID.values()):
            key = dict(split=sp, depth=depth, hidden=hid, dropout=drop, epochs=a.epochs)
            if a.featurizer != "none": key["featurizer"] = a.featurizer
            if len(done) and set(key) <= set(done.columns) and (done[list(key)] == pd.Series(key)).all(1).any(): continue
            run = f"runs/sweep/{sp}_d{depth}_h{hid}_p{drop}_e{a.epochs}_{a.featurizer}"; t = time.time()
            extra = ["--molecule-featurizers", a.featurizer] if a.featurizer != "none" else []
            subprocess.run(["chemprop", "train", "--data-path", f"{P}_train.csv", f"{P}_val.csv", f"{P}_val.csv",
                            "--task-type", "classification", "--smiles-columns", "smiles", "--target-columns", *labels,
                            "--epochs", str(a.epochs), "--depth", str(depth), "--message-hidden-dim", str(hid),
                            "--dropout", str(drop), "--data-seed", "0", "--pytorch-seed", "0", "--output-dir", run, *extra],
                           check=True, capture_output=True)
            subprocess.run(["chemprop", "predict", "--test-path", f"{P}_val.csv", "--smiles-columns", "smiles",
                            "--model-paths", run, "--preds-path", f"{run}/val_preds.csv", *extra], check=True, capture_output=True)
            roc, pr, _ = macro(va[labels].values, pd.read_csv(f"{run}/val_preds.csv")[labels].values)
            row = {**key, "val_roc": roc, "val_pr": pr, "minutes": round((time.time() - t) / 60, 1)}
            print(row, flush=True)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    df = pd.read_csv(OUT)
    print(df.sort_values(["split", "val_roc"], ascending=[True, False]).round(4).to_string(index=False))
