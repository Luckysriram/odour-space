"""Package the tuned Chemprop ensemble for the API.
Copies runs/chemprop_tuned_random_s0/m*/model_0/best.pt to api/models/chemprop/model_<k>.pt and writes
api/chemprop_assets.npz: dataset SMILES and labels, 300-d embeddings (member 0, first FFN layer) and UMAP 2D coordinates.
The shipped ensemble is the one scored in the results table (random_s0: test ROC-AUC 0.872 / PR-AUC 0.356), so the
README numbers describe exactly the model behind the API. It was trained on 80% of the data.
Also checks that in-process predictions match `chemprop predict` on the random_s0 test set.
Usage: python api/build_chemprop_assets.py   (after the phase 3 runs)"""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
RUN, OUT = ROOT / "runs/chemprop_tuned_random_s0", ROOT / "api/models/chemprop"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for k, p in enumerate(sorted(RUN.glob("m*/model_0/best.pt"))): shutil.copy(p, OUT / f"model_{k}.pt")
    df = pd.read_csv(ROOT / "data/clean.csv"); labels = [c for c in df.columns if c != "smiles"]
    score = json.load(open(ROOT / "results/chemprop_tuned_clip_random_s0.json"))  # as served: descriptor inputs clipped
    metrics = f"random_s0 test: ROC-AUC {score['macro_roc_auc']:.3f}, PR-AUC {score['macro_pr_auc']:.3f} (492 molecules)"
    tmp = ROOT / "api/chemprop_assets.npz"
    np.savez_compressed(tmp, smiles=np.array(df.smiles.tolist(), dtype=str), labels=np.array(labels, dtype=str), true=df[labels].values.astype(np.uint8),
                        emb=np.zeros((len(df), 1), np.float32), xy=np.zeros((len(df), 2), np.float32),
                        name="chemprop-dmpnn-rdkit2d-v1", metrics=metrics)
    from api.chemprop_predictor import ChempropPredictor
    pr = ChempropPredictor(OUT, tmp)
    emb = np.concatenate([pr.embed_many(list(df.smiles[i:i + 256])) for i in range(0, len(df), 256)])
    import umap
    xy = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0).fit_transform(emb)
    np.savez_compressed(tmp, smiles=np.array(df.smiles.tolist(), dtype=str), labels=np.array(labels, dtype=str), true=df[labels].values.astype(np.uint8),
                        emb=emb.astype(np.float16), xy=xy.astype(np.float32), name="chemprop-dmpnn-rdkit2d-v1", metrics=metrics)
    # consistency check against the CLI predictions behind the results table
    te = pd.read_csv(ROOT / "data/splits/random_s0_test.csv")
    cli = pd.read_csv(ROOT / "results/chemprop_tuned_random_s0_preds.csv")[labels].values
    pr = ChempropPredictor(OUT, tmp)
    from api.chemprop_predictor import load_models
    pr.models = load_models(sorted(OUT.glob("*.pt")), clip=False)  # the CLI doesn't clip; compare like with like
    mine = np.concatenate([pr.predict_many(list(te.smiles[i:i + 64])) for i in range(0, len(te), 64)])
    print(f"max |API - CLI| probability difference on {len(te)} test molecules: {np.abs(mine - cli).max():.2e}")
    print(f"saved {OUT} ({len(list(OUT.glob('*.pt')))} models) and {tmp} ({tmp.stat().st_size / 1e6:.1f} MB)")
