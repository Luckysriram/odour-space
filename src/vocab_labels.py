"""Phase 7, step 25a: which source describes each molecule, and which of the 138 words each source uses at all.
The OpenPOM GS-LF set merges GoodScents (GS) and Leffingwell (LF) descriptors. A molecule described by only one source
can only carry that source's words, so for a word its source never uses, '0' means 'not asked', not 'doesn't smell of it'.
Maps Pyrfume GoodScents and Leffingwell molecules onto data/clean.csv SMILES (same cleaning as src/splits.py: largest
fragment, stereo removed), then writes:
  data/label_sources.csv          (committed) per label: n molecules carrying it via GS-only / LF-only / both, and whether
                                   each source's vocabulary has the word (GS: raw descriptor tokens; LF: its 113 columns,
                                   with jasmine->jasmin, rum->rummy)
  data/external/molecule_sources.csv (gitignored) per molecule: in_gs, in_lf
  results/vocab_labels.md
Usage: python src/vocab_labels.py   (needs data/external/goodscents and data/external/leffingwell from Pyrfume)"""
import re
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
CH = rdMolStandardize.LargestFragmentChooser()
LF_ALIAS = {"jasmine": "jasmin", "rum": "rummy"}

def flat(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None: return None
    m = CH.choose(m); Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)

def norm(word): return re.sub(r"\W+", "_", word.strip()).lower()

if __name__ == "__main__":
    clean = pd.read_csv("data/clean.csv"); labels = [c for c in clean.columns if c != "smiles"]
    # GoodScents
    gb = pd.read_csv("data/external/goodscents/behavior.csv"); gs_ = pd.read_csv("data/external/goodscents/stimuli.csv")
    gm = pd.read_csv("data/external/goodscents/molecules.csv")
    g = gb.merge(gs_[["Stimulus", "CID"]], on="Stimulus").merge(gm[["CID", "IsomericSMILES"]], on="CID")
    g["smiles"] = [flat(s) for s in g.IsomericSMILES]
    gs_tokens = pd.Series([norm(t) for d in gb.Descriptors.dropna() for t in d.split(";") if t.strip()]).value_counts()
    # Leffingwell
    lb = pd.read_csv("data/external/leffingwell/behavior.csv"); ls_ = pd.read_csv("data/external/leffingwell/stimuli.csv")
    l = lb.merge(ls_[["Stimulus", "IsomericSMILES"]], on="Stimulus"); l["smiles"] = [flat(s) for s in l.IsomericSMILES]
    lf_vocab = {norm(LF_ALIAS.get(c, c)) for c in lb.columns if c != "Stimulus"}
    in_gs, in_lf = clean.smiles.isin(set(g.smiles.dropna())), clean.smiles.isin(set(l.smiles.dropna()))
    src = pd.DataFrame({"smiles": clean.smiles, "in_gs": in_gs, "in_lf": in_lf})
    src.to_csv("data/external/molecule_sources.csv", index=False)
    Y = clean[labels].values.astype(bool)
    rows = []
    for j, lab in enumerate(labels):
        rows.append({"label": lab, "gs_vocab": lab in gs_tokens.index, "gs_token_count": int(gs_tokens.get(lab, 0)), "lf_vocab": lab in lf_vocab,
                     "pos_gs_only": int((Y[:, j] & in_gs & ~in_lf).sum()), "pos_lf_only": int((Y[:, j] & in_lf & ~in_gs).sum()),
                     "pos_both": int((Y[:, j] & in_gs & in_lf).sum()), "pos_neither": int((Y[:, j] & ~in_gs & ~in_lf).sum())})
    t = pd.DataFrame(rows); t.to_csv("data/label_sources.csv", index=False)
    cov = pd.Series({"molecules": len(clean), "GS only": int((in_gs & ~in_lf).sum()), "LF only": int((in_lf & ~in_gs).sum()),
                     "both": int((in_gs & in_lf).sum()), "neither (not matched)": int((~in_gs & ~in_lf).sum())})
    odd = t[(~t.gs_vocab & (t.pos_gs_only > 0)) | (~t.lf_vocab & (t.pos_lf_only > 0))]
    md = ["# Which source describes what (phase 7, step 25a)", "", "Molecules by source:", "", cov.to_markdown(), "",
          f"Words missing from GoodScents' raw vocabulary: {', '.join(t.label[~t.gs_vocab]) or 'none'}", "",
          f"Words missing from Leffingwell's vocabulary: {', '.join(t.label[~t.lf_vocab]) or 'none'}", "",
          "Labels that appear on molecules from a source whose vocabulary lacks the word (would mean the mapping isn't by exact word):", "",
          odd.to_markdown(index=False) if len(odd) else "(none)", "", "Per label: `data/label_sources.csv`.", ""]
    open("results/vocab_labels.md", "w").write("\n".join(md)); print("\n".join(md))
