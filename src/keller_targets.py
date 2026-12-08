"""Phase 7, step 29a: per-molecule perception targets from Keller & Vosshall 2016 (BMC Neuroscience 17:55; Pyrfume
keller_2016): 55 people, 480 molecules, each at two dilutions.
Conventions as in the DREAM olfaction challenge built on this data:
  - intensity: mean 0-100 rating at the 1/1000 dilution (so concentration doesn't confound it; 422 molecules have it)
  - pleasantness, familiarity and the 20 descriptors (0-100 applicability): at the molecule's higher concentration
  - averages over the people who reported smelling something; rating 'n' kept for weighting.
SMILES cleaned like src/splits.py (largest fragment, stereo removed).
Writes data/external/keller_targets.csv (gitignored) and prints the overlap with data/clean.csv.
Usage: python src/keller_targets.py"""
import numpy as np, pandas as pd
from vocab_labels import flat

if __name__ == "__main__":
    b = pd.read_csv("data/external/keller_2016/behavior.csv", usecols=["Stimulus", "Subject", "MeasurementValue", "Value"])
    st = pd.read_csv("data/external/keller_2016/stimuli.csv", dtype={"CIDs": str}); mol = pd.read_csv("data/external/keller_2016/molecules.csv", dtype={"CID": str})
    st["dilution"] = st.Ratio.map(lambda r: float(r.split("/")[1]))
    smelled = b[b.MeasurementValue == "CAN OR CAN'T SMELL"].assign(ok=lambda d: d.Value == "I smell something")[["Stimulus", "Subject", "ok"]]
    r = b[~b.MeasurementValue.isin(["CAN OR CAN'T SMELL", "KNOW OR DON'T KNOW THE SMELL", "THE ODOR IS:"])].copy()
    r["v"] = pd.to_numeric(r.Value, errors="coerce")
    r = r.merge(smelled, on=["Stimulus", "Subject"]); r = r[r.ok & r.v.notna()]
    m = r.groupby(["Stimulus", "MeasurementValue"]).v.agg(["mean", "size"]).reset_index().merge(st[["Stimulus", "CIDs", "dilution"]], on="Stimulus")
    m["CID"] = m.CIDs.astype(str)
    high = m.loc[m.groupby(["CID", "MeasurementValue"]).dilution.idxmin()]           # higher concentration = smaller dilution
    wide = high.pivot(index="CID", columns="MeasurementValue", values="mean")
    inten = m[(m.MeasurementValue == "HOW STRONG IS THE SMELL?") & (m.dilution == 1000)].set_index("CID")["mean"]
    out = pd.DataFrame({"intensity": inten}).join(wide.rename(columns={"HOW PLEASANT IS THE SMELL?": "pleasantness", "HOW FAMILIAR IS THE SMELL?": "familiarity"})
                                                .drop(columns=["HOW STRONG IS THE SMELL?"]), how="outer")
    out.columns = [c.lower().replace("/", "_").replace(" ", "_") for c in out.columns]
    smi = mol.set_index("CID").CanonicalSMILES
    out.insert(0, "smiles", [flat(smi.get(c)) for c in out.index]); out.index.name = "cid"
    out = out[out.smiles.notna()].reset_index()
    out.to_csv("data/external/keller_targets.csv", index=False)
    ours = set(pd.read_csv("data/clean.csv").smiles)
    print(f"{len(out)} molecules ({out.intensity.notna().sum()} with intensity at 1/1000); in our 4,919: {out.smiles.isin(ours).sum()}")
    print(out.drop(columns=["cid", "smiles"]).describe().T[["count", "mean", "std"]].round(1).to_string())
