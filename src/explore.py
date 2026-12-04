"""Phase 1 exploration on the cleaned data (run python src/splits.py first).
- results/molecules_sample.png : 20 random molecules drawn with their labels
- results/label_cooccurrence.png : P(column label | row label) for the 25 most common labels
- prints the most frequent pairs and the strongest pairs by lift (min 20 shared molecules)
Usage: python src/explore.py [--seed 0]"""
import argparse
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    df = pd.read_csv("data/clean.csv")
    labels = [c for c in df.columns if c != "smiles"]
    Y = df[labels].values.astype(int)

    sample = df.sample(20, random_state=a.seed)
    legends = [", ".join(l for l in labels if r[l])[:45] for _, r in sample.iterrows()]
    img = Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in sample.smiles], molsPerRow=5,
                               subImgSize=(300, 260), legends=legends)
    img.save("results/molecules_sample.png")
    print("20 random molecules (seed %d):" % a.seed)
    for s, l in zip(sample.smiles, legends): print(f"  {s:45s} {l}")

    C = Y.T @ Y                              # C[i, j] = molecules carrying both i and j
    n = np.diag(C).astype(float)
    cond = C / n[:, None]                    # P(j | i)
    lift = cond / (n / len(Y))[None, :]      # P(j | i) / P(j)
    top = np.argsort(-n)[:25]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    M = cond[np.ix_(top, top)].copy(); np.fill_diagonal(M, np.nan)
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.6)
    ax.set_xticks(range(25), [labels[i] for i in top], rotation=90); ax.set_yticks(range(25), [labels[i] for i in top])
    ax.set_xlabel("column label"); ax.set_ylabel("row label")
    ax.set_title("P(column | row) for the 25 most common labels")
    fig.colorbar(im, ax=ax, shrink=0.8); fig.savefig("results/label_cooccurrence.png", dpi=150, bbox_inches="tight")

    iu = [(i, j) for i in range(len(labels)) for j in range(i + 1, len(labels))]
    pairs = pd.DataFrame([(labels[i], labels[j], C[i, j], cond[i, j], cond[j, i], lift[i, j]) for i, j in iu],
                         columns=["a", "b", "both", "P(b|a)", "P(a|b)", "lift"])
    pd.set_option("display.width", 120)
    print("\nmost frequent pairs:\n", pairs.nlargest(10, "both").round(2).to_string(index=False))
    print("\nstrongest pairs by lift (>=20 shared):\n", pairs[pairs.both >= 20].nlargest(10, "lift").round(2).to_string(index=False))
    print("\nsingle-label molecules: %d of %d; labels per molecule mean %.2f" % ((Y.sum(1) == 1).sum(), len(Y), Y.sum(1).mean()))
    print("saved results/molecules_sample.png and results/label_cooccurrence.png")
