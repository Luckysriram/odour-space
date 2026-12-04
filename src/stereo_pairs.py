"""Phase 4b helper: find stereoisomer pairs in the Pyrfume Leffingwell set (data/external/leffingwell/) and
write data/stereo_pairs_leffingwell.csv. A pair is two entries with the same flat (non-stereo) SMILES, both fully
written with stereo, that differ only in stereo. kind = enantiomers (every centre inverted, i.e. mirror images),
EZ (only double-bond geometry differs) or diastereomers (anything else).
Usage: python src/stereo_pairs.py"""
import itertools
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
LEFF = "data/external/leffingwell"

def smi(m, iso=True): return Chem.MolToSmiles(m, isomericSmiles=iso)

def mirror(m):
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW: a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW: a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return m

def no_tetra(m):
    m = Chem.Mol(m)
    for a in m.GetAtoms(): a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return m

def no_ez(m):
    m = Chem.Mol(m)
    for bd in m.GetBonds(): bd.SetStereo(Chem.BondStereo.STEREONONE); bd.SetBondDir(Chem.BondDir.NONE)
    return Chem.MolFromSmiles(Chem.MolToSmiles(m))

def fully_specified(m):
    return all(si.specified == Chem.StereoSpecified.Specified for si in Chem.FindPotentialStereo(m))

def load_leffingwell():
    b = pd.read_csv(f"{LEFF}/behavior.csv"); st = pd.read_csv(f"{LEFF}/stimuli.csv")
    df = b.merge(st[["Stimulus", "IsomericSMILES", "name"]], on="Stimulus")
    labels = [c for c in b.columns if c != "Stimulus"]
    mols = [Chem.MolFromSmiles(s) for s in df.IsomericSMILES]
    ok = [m is not None for m in mols]
    df, mols = df[ok].reset_index(drop=True), [m for m in mols if m is not None]
    df = pd.concat([df, pd.DataFrame({"iso": [smi(m) for m in mols], "flat": [smi(m, False) for m in mols],
                                      "full_stereo": [fully_specified(m) for m in mols]})], axis=1)
    return df, mols, labels

if __name__ == "__main__":
    df, mols, labels = load_leffingwell()
    rows = []
    for flat, g in df.groupby("flat"):
        for i, j in itertools.combinations(g.index, 2):
            a, b = df.loc[i], df.loc[j]
            if a.iso == b.iso or a.iso == a.flat or b.iso == b.flat or not (a.full_stereo and b.full_stereo): continue
            ma, mb = mols[i], mols[j]
            if smi(mirror(ma)) == b.iso: kind = "enantiomers"
            elif smi(no_tetra(ma)) != smi(no_tetra(mb)) and smi(no_ez(ma)) == smi(no_ez(mb)): kind = "EZ"
            else: kind = "diastereomers"
            la, lb = {l for l in labels if a[l]}, {l for l in labels if b[l]}
            rows.append({"kind": kind, "name_a": a["name"], "smiles_a": a.iso, "labels_a": ";".join(sorted(la)),
                         "name_b": b["name"], "smiles_b": b.iso, "labels_b": ";".join(sorted(lb)),
                         "label_jaccard": len(la & lb) / max(len(la | lb), 1), "source": "Pyrfume Leffingwell (doi 10.5281/zenodo.4085098)"})
    out = pd.DataFrame(rows).sort_values(["kind", "label_jaccard"])
    out.to_csv("data/stereo_pairs_leffingwell.csv", index=False)
    print(out.groupby("kind").label_jaccard.agg(["count", "mean"]).round(3).to_string())
    print(out[["kind", "name_a", "name_b", "labels_a", "labels_b"]].to_string(index=False, max_colwidth=45))
