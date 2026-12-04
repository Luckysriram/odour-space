"""Phase 4b: the stereo blind spot.

1. data/enantiomer_pairs.csv lists enantiomer pairs with their odour (Leffingwell, "Chirality & Odour Perception").
   Each row gives the structure with atom-map numbers = the locants used in `config` (e.g. [CH:4] for "4R"),
   so the CIP check compares each locant's label (issue D: the old check joined labels without locants and
   could never match multi-centre molecules like menthol). The stereo SMILES is built from the map + config:
   of all stereoisomers of the mapped structure, the one whose CIP labels match `config` exactly.
2. Checks: every row resolves to exactly one isomer; the two rows of a pair are mirror images; both collapse to the
   same non-stereo SMILES (the model input), and where Pyrfume Leffingwell has the same isomer under a stereo
   SMILES, it is reported (cross-check of the locant assignment).
3. Shows what the trained models see: one input per pair, so one prediction for two different smells.
Writes data/enantiomer_pairs_resolved.csv.
Usage: python src/chirality.py"""
import os
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdCIPLabeler
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
RDLogger.DisableLog("rdApp.*")

def locant_cip(m):
    m = Chem.Mol(m); rdCIPLabeler.AssignCIPLabels(m)
    return {a.GetAtomMapNum(): a.GetProp("_CIPCode") for a in m.GetAtoms() if a.GetAtomMapNum() and a.HasProp("_CIPCode")}

def parse_config(config):
    return {int(c[:-1]): c[-1] for c in config.replace(" ", "").split(",")}

def resolve(mapped_smiles, config):
    """Return stereo SMILES (maps removed) of the unique stereoisomer whose locant CIP labels equal config."""
    want = parse_config(config)
    hits = []
    opts = StereoEnumerationOptions(onlyUnassigned=True, tryEmbedding=True, unique=True)
    for iso in EnumerateStereoisomers(Chem.MolFromSmiles(mapped_smiles), options=opts):
        if locant_cip(iso) == want:
            for a in iso.GetAtoms(): a.SetAtomMapNum(0)
            hits.append(Chem.MolToSmiles(iso))
    hits = sorted(set(hits))
    if len(hits) != 1: raise ValueError(f"{mapped_smiles} {config}: {len(hits)} matching isomers")
    return hits[0]

def mirror(smiles):
    m = Chem.MolFromSmiles(smiles)
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW: a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW: a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return Chem.MolToSmiles(m)

def flat(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)

if __name__ == "__main__":
    pairs = pd.read_csv("data/enantiomer_pairs.csv")
    pairs["smiles"] = [resolve(r.mapped_smiles, r.config) for r in pairs.itertuples()]
    pairs["flat_smiles"] = pairs.smiles.map(flat)

    leff = {}
    if os.path.exists("data/external/leffingwell/stimuli.csv"):
        st = pd.read_csv("data/external/leffingwell/stimuli.csv")
        for s, n in zip(st.IsomericSMILES, st.name):
            m = Chem.MolFromSmiles(s)
            if m: leff.setdefault(Chem.MolToSmiles(m), []).append(str(n))
    clean = set(pd.read_csv("data/clean.csv").smiles)

    problems = 0
    print(f"{'pair':24s} {'config':9s} {'stereo SMILES':42s} {'Leffingwell entry':22s} odour")
    for name, g in pairs.groupby("name", sort=False):
        a, b = g.iloc[0], g.iloc[1]
        checks = {"mirror images": mirror(a.smiles) == b.smiles, "same model input": a.flat_smiles == b.flat_smiles}
        for r in (a, b):
            print(f"{name:24s} {r.config:9s} {r.smiles:42s} {', '.join(leff.get(r.smiles, ['-']))[:22]:22s} {r.odour[:55]}")
        bad = [k for k, v in checks.items() if not v]
        problems += len(bad)
        print(f"{'':24s} checks: {'ok' if not bad else 'FAILED ' + ', '.join(bad)}; "
              f"flat SMILES {'is' if a.flat_smiles in clean else 'is NOT'} in the training data\n")
    pairs.drop(columns="mapped_smiles").to_csv("data/enantiomer_pairs_resolved.csv", index=False)
    n = pairs.name.nunique()
    print(f"{n} pairs, {problems} failed checks. Every pair collapses to one non-stereo SMILES, so a model trained on "
          f"data/clean.csv must give both enantiomers the same prediction ({pairs.drop_duplicates('name').flat_smiles.isin(clean).sum()} of {n} are in the training data).")
    print("saved data/enantiomer_pairs_resolved.csv")
