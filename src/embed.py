"""Phase 4c: odour-space map, nearest neighbours, and how well each space groups molecules by smell.

Spaces compared:
  fingerprint  Morgan r2 count fingerprints, cosine distance
  tanimoto     Morgan r2 bit fingerprints, Tanimoto similarity (classic structural similarity)
  gnn          Chemprop learned embedding (first FFN layer, 300-d) of the tuned model trained on random_s0 train,
               from `chemprop fingerprint --ffn-block-index 1` -> results/embeddings_ffn1_0.npz (rows = data/clean.csv)

Fair neighbour test: every random_s0 *test* molecule looks up its k nearest *train* molecules in each space
(the GNN never saw the test molecules' labels). We report mean label Jaccard with the neighbours and kNN macro ROC-AUC.
Musk check: for the musk-labelled test molecules, what fraction of their 10 train neighbours are musks, split by
structural class (macrocycle vs other), i.e. does a space put structurally different musks together?

Outputs: results/umap_fingerprint.png, results/umap_gnn.png, results/neighbours.md, printed summary.
Usage: python src/embed.py [--emb results/embeddings_ffn1_0.npz] [--k 10]"""
import argparse
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import umap
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.neighbors import NearestNeighbors
from baseline import featurize
from score_preds import macro
RDLogger.DisableLog("rdApp.*")

QUERIES = {"vanillin": "COc1cc(C=O)ccc1O", "ethyl butyrate": "CCCC(=O)OCC", "linalool": "C=CC(C)(O)CCC=C(C)C",
           "limonene": "C=C(C)C1CC=C(C)CC1", "muscone": "CC1CCCCCCCCCCCCC(=O)C1", "galaxolide": "CC1COCc2cc3c(cc21)C(C)(C)C(C)C3(C)C",
           "ambroxide": "CC1(C)CCCC2(C)C1CCC1(C)OCCC12"}
FAMILIES = ["citrus", "woody", "sulfurous", "musk", "fruity"]

def canon(s):
    m = Chem.MolFromSmiles(s); return Chem.MolToSmiles(m) if m else None

def tanimoto_knn(fps_q, fps_ref, k):
    idx = np.zeros((len(fps_q), k), dtype=int)
    for i, fp in enumerate(fps_q):
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, fps_ref)); idx[i] = np.argsort(-sims)[:k]
    return idx

def max_ring(smiles):
    return max((len(r) for r in Chem.GetSymmSSSR(Chem.MolFromSmiles(smiles))), default=0)

def knn_scores(idx, Ytr, Yte):
    P = Ytr[idx].mean(1)  # kNN label frequencies as scores
    inter = (Ytr[idx] & Yte[:, None, :]).sum(2); union = (Ytr[idx] | Yte[:, None, :]).sum(2)
    jac = np.where(union > 0, inter / np.maximum(union, 1), 0).mean()
    roc, pr, _ = macro(Yte, P)
    return jac, roc, pr

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--emb", default="results/embeddings_ffn1_0.npz")
    ap.add_argument("--k", type=int, default=10); a = ap.parse_args()
    df = pd.read_csv("data/clean.csv"); labels = [c for c in df.columns if c != "smiles"]
    Y = df[labels].values.astype(bool)
    spaces = {"fingerprint": featurize(df.smiles), "gnn": np.load(a.emb)["H"]}
    assert len(spaces["gnn"]) == len(df)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in df.smiles]

    # fair neighbour test on random_s0: test molecules vs train molecules
    pos = {s: i for i, s in enumerate(df.smiles)}
    tr = [pos[s] for s in pd.read_csv("data/splits/random_s0_train.csv").smiles]
    te = [pos[s] for s in pd.read_csv("data/splits/random_s0_test.csv").smiles]
    rows, idxs = [], {}
    for name, Z in spaces.items():
        nn = NearestNeighbors(n_neighbors=a.k, metric="cosine").fit(Z[tr]); idxs[name] = nn.kneighbors(Z[te])[1]
    idxs["tanimoto"] = tanimoto_knn([fps[i] for i in te], [fps[i] for i in tr], a.k)
    for name, idx in idxs.items():
        jac, roc, pr = knn_scores(idx, Y[tr], Y[te])
        rows.append({"space": name, f"label_jaccard@{a.k}": jac, "knn_macro_roc": roc, "knn_macro_pr": pr})
    res = pd.DataFrame(rows).set_index("space")
    print(f"random_s0 test molecules ({len(te)}) vs their {a.k} nearest train molecules:\n{res.round(3).to_string()}")

    # musk check: macrocyclic vs other musks among test molecules
    mi = labels.index("musk"); te_arr = np.array(te)
    musk_te = np.where(Y[te_arr, mi])[0]
    macro_flag = np.array([max_ring(df.smiles[te_arr[j]]) >= 12 for j in musk_te])
    tr_macro = np.array([max_ring(df.smiles[i]) >= 12 for i in tr])
    print(f"\nmusk test molecules: {len(musk_te)} ({macro_flag.sum()} macrocyclic, {(~macro_flag).sum()} other)")
    musk_rows = []
    for name, idx in idxs.items():
        nb = idx[musk_te]; is_musk = Y[np.array(tr)][nb, mi]
        row = {"space": name, "musk_neighbours_all": is_musk.mean()}
        for flag, tag in ((True, "macrocyclic"), (False, "other")):
            sel = macro_flag == flag
            if sel.any():
                row[f"musk_neighbours_{tag}"] = is_musk[sel].mean()
                # of the musk neighbours, how many are structurally different (other class)?
                nbm = nb[sel][is_musk[sel].astype(bool)]
                row[f"cross_class_{tag}"] = (tr_macro[nbm] != flag).mean() if len(nbm) else np.nan
        musk_rows.append(row)
    musk = pd.DataFrame(musk_rows).set_index("space")
    print(musk.round(3).to_string())

    # named queries (canonicalised first: issue E) -> markdown of neighbours in each space (all molecules)
    md = ["# Nearest neighbours by space\n", f"Neighbour test (random_s0 test vs train, k={a.k}):\n", res.round(3).to_markdown(), "\n",
          "Musk check (share of the 10 train neighbours of musk test molecules that are musks; cross_class = share of those musk neighbours from the other structural class):\n",
          musk.round(3).to_markdown(), "\n"]
    canon_index = {s: i for i, s in enumerate(df.smiles)}
    for qname, smi in QUERIES.items():
        c = canon(smi); i = canon_index.get(c)
        if i is None:
            print(f"{qname}: not in dataset"); md.append(f"\n## {qname}\nnot in dataset\n"); continue
        md.append(f"\n## {qname} `{c}`\nlabels: {', '.join(l for l, v in zip(labels, Y[i]) if v)}\n")
        for name in ("tanimoto", "fingerprint", "gnn"):
            if name == "tanimoto":
                nb = np.argsort(-np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps)))[1:6]
            else:
                nb = NearestNeighbors(n_neighbors=6, metric="cosine").fit(spaces[name]).kneighbors(spaces[name][i:i + 1])[1][0][1:]
            md.append(f"\n**{name}**\n\n| neighbour | labels |\n|---|---|")
            md += [f"| `{df.smiles[j]}` | {', '.join(l for l, v in zip(labels, Y[j]) if v)} |" for j in nb]
    open("results/neighbours.md", "w").write("\n".join(md) + "\n")

    for name in ("fingerprint", "gnn"):
        xy = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0).fit_transform(spaces[name])
        np.save(f"results/umap_{name}.npy", xy)
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.scatter(xy[:, 0], xy[:, 1], s=3, c="#d0d0d0")
        for fam in FAMILIES:
            m = Y[:, labels.index(fam)]
            ax.scatter(xy[m, 0], xy[m, 1], s=6, label=f"{fam} ({m.sum()})")
        ax.legend(markerscale=3); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"Odour space, {name} features (UMAP, all {len(df)} molecules)")
        fig.savefig(f"results/umap_{name}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("\nsaved results/umap_fingerprint.png, results/umap_gnn.png, results/neighbours.md")
