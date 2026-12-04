"""Clean the dataset and write fixed train/val/test splits.

- strips salts / counter-ions (keeps the largest fragment)
- merges duplicate molecules (labels OR-ed together)
- renames labels to snake_case (Chemprop CLI can't take spaces)
- writes data/clean.csv and data/splits/{random,scaffold}_s{seed}_{train,val,test}.csv

Usage: python src/splits.py
"""
import os, re
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")
import warnings; warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
RAW = "data/curated_GS_LF_merged_4983.csv"

def clean(path=RAW):
    df = pd.read_csv(path)
    labels = [c for c in df.columns if c not in ("nonStereoSMILES", "descriptors")]
    chooser = rdMolStandardize.LargestFragmentChooser()
    smiles = pd.Series([Chem.MolToSmiles(chooser.choose(Chem.MolFromSmiles(s))) for s in df.nonStereoSMILES], name="smiles")
    n_frag = df.nonStereoSMILES.str.contains(r"\.").sum()
    merged = pd.concat([smiles, df[labels]], axis=1).groupby("smiles", sort=False)[labels].max().reset_index()
    merged.columns = ["smiles"] + [re.sub(r"\W+", "_", l.strip()).lower() for l in labels]
    print(f"{len(df)} rows, {n_frag} multi-fragment, {len(df) - len(merged)} merged duplicates -> {len(merged)} molecules")
    return merged

def split_indices(smiles, kind, seed, frac=(0.8, 0.1, 0.1)):
    n, rng = len(smiles), np.random.default_rng(seed)
    if kind == "random":
        idx = list(rng.permutation(n))
    else:
        groups = {}
        for i, s in enumerate(smiles):
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False)
            groups.setdefault(sc, []).append(i)
        ordered = sorted(groups.values(), key=lambda g: (len(g), rng.random()), reverse=True)
        idx = [i for g in ordered for i in g]
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return idx[:a], idx[a:b], idx[b:]

if __name__ == "__main__":
    df = clean()
    df.to_csv("data/clean.csv", index=False)
    os.makedirs("data/splits", exist_ok=True)
    for kind in ("random", "scaffold"):
        for seed in (0, 1, 2):
            for part, ix in zip(("train", "val", "test"), split_indices(df.smiles.tolist(), kind, seed)):
                df.iloc[ix].to_csv(f"data/splits/{kind}_s{seed}_{part}.csv", index=False)
    print("wrote data/clean.csv and 18 split files in data/splits/")
