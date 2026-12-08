"""Phase 6, step 21: do atom attributions point at the chemistry that's known to carry a smell?
For labels with a textbook functional group, take molecules the served model never trained on (random_s0 val + test)
that contain the group and are predicted 'likely' for the label (>= the API threshold). Hit = the top-scoring atom
lies on the group. Chance = the group's share of the molecule's heavy atoms (what a random atom would score).
Methods: occlusion (delete each atom, descriptors recomputed) and integrated gradients (graph features only).
Rows whose label ends in a space re-score the same molecules against the whole aromatic ring, because deleting any
ring atom also destroys the ring's group. Also reports how much of each logit integrated gradients can assign to the graph at all.
Writes results/attribution.md and results/attribution_examples.png.
Usage: python src/attribution.py   (needs api/models/chemprop, api/confidence.json)"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from api.chemprop_predictor import ChempropPredictor
from api.explain import occlusion, integrated_gradients

GROUPS = {"sulfurous": ("sulfur atom", "[#16]"),
          "alliaceous": ("sulfur atom", "[#16]"),
          "fruity": ("ester group", "[CX3](=O)[OX2][#6]"),
          "nutty": ("aromatic ring nitrogen (pyrazine, pyridine, thiazole...)", "[n]"),
          "phenolic": ("phenol OH", "[OX2H]c"),
          "fishy": ("amine nitrogen", "[NX3;!$(N-C=[O,S]);!a]"),
          "aldehydic": ("aldehyde group", "[CX3H1](=O)[#6]"),
          "cheesy": ("carboxylic acid", "C(=O)[OX2H1]"),
          "nutty ": ("whole aromatic ring that contains the nitrogen", "ring:[n]"),
          "phenolic ": ("phenol OH or its ring", "ring:[OX2H]c")}

def group_atoms(m, spec):
    """Atoms matched by the SMARTS; with 'ring:', also every atom of the aromatic rings those matches touch."""
    ring = spec.startswith("ring:"); patt = Chem.MolFromSmarts(spec.removeprefix("ring:"))
    hits = {a for t in m.GetSubstructMatches(patt) for a in t}
    if ring:
        for r in m.GetRingInfo().AtomRings():
            if hits & set(r) and all(m.GetAtomWithIdx(a).GetIsAromatic() for a in r): hits |= set(r)
    return hits

if __name__ == "__main__":
    pr = ChempropPredictor(ROOT / "api/models/chemprop", ROOT / "api/chemprop_assets.npz"); L = pr.labels
    served = pr
    if (ROOT / "api/models/openpom").exists():  # the served model (Chemprop + OpenPOM average): occlusion runs on it
        from api.combined_predictor import CombinedPredictor
        served = CombinedPredictor(pr, ROOT / "api/models/openpom")
    print("occlusion on", type(served).__name__, "| integrated gradients on the Chemprop half")
    thr = json.load(open(ROOT / "api/confidence.json"))["threshold"]
    unseen = pd.concat([pd.read_csv(ROOT / f"data/splits/random_s0_{p}.csv") for p in ("val", "test")]).reset_index(drop=True)
    P = np.concatenate([served.predict_many(list(unseen.smiles[i:i + 128])) for i in range(0, len(unseen), 128)])
    rows, share, examples = [], [], {}
    for lab, (gname, smarts) in GROUPS.items():
        j = L.index(lab.strip())
        for s, p in zip(unseen.smiles, P[:, j]):
            m = Chem.MolFromSmiles(s)
            hits = group_atoms(m, smarts)
            if p < thr or not hits or len(hits) == m.GetNumAtoms(): continue
            occ, failed = occlusion(served.logits_many, s, j)
            ig, full, empty = integrated_gradients(pr.models, pr._batch, s, j)
            rows.append({"label": lab, "group": gname, "smiles": s, "p": p, "chance": len(hits) / m.GetNumAtoms(),
                         "occlusion_hit": int(np.argmax(occ)) in hits, "ig_hit": int(np.argmax(ig)) in hits,
                         "occlusion_failed_atoms": len(failed)})
            if lab == lab.strip(): share.append({"label": lab, "logit": full, "graph_part": full - empty})
            if lab == lab.strip(): examples.setdefault(lab, (s, occ))
    r = pd.DataFrame(rows)
    t = r.groupby(["label", "group"]).agg(molecules=("smiles", "size"), chance=("chance", "mean"),
                                          occlusion=("occlusion_hit", "mean"), integrated_gradients=("ig_hit", "mean")).round(2)
    r0 = r[r.label == r.label.str.strip()]  # the 'all' row counts each molecule once, with the strict groups
    allrow = pd.DataFrame([{"molecules": len(r0), "chance": r0.chance.mean(), "occlusion": r0.occlusion_hit.mean(),
                            "integrated_gradients": r0.ig_hit.mean()}], index=pd.MultiIndex.from_tuples([("all", "")])).round(2)
    t = pd.concat([t, allrow])
    sh = pd.DataFrame(share)
    graph_share = float((sh.graph_part.abs() / (sh.graph_part.abs() + (sh.logit - sh.graph_part).abs())).median())
    from api.explain import draw
    from PIL import Image, ImageDraw
    import io
    ex = list(examples.items())[:8]
    if ex:
        W = Image.new("RGB", (280 * 4, 304 * ((len(ex) + 3) // 4)), "white"); dr = ImageDraw.Draw(W)
        for k, (lab, (s, sc)) in enumerate(ex):
            x, y = 280 * (k % 4), 304 * (k // 4)
            W.paste(Image.open(io.BytesIO(draw(s, sc, 280, png=True))).convert("RGB"), (x, y + 22)); dr.text((x + 8, y + 6), lab, fill="black")
        W.save(ROOT / "results/attribution_examples.png")
    md = ["# Atom attributions (phase 6, step 21)", "",
          f"Served model ({type(served).__name__}; integrated gradients on its Chemprop half). Molecules: random_s0 validation + test (never trained on), "
          f"containing the group and predicted ≥ {thr} for the label. Hit = top-scoring atom lies on the group; chance = the group's share of heavy atoms.", "",
          t.to_markdown(), "",
          f"Integrated gradients can only assign the part of the logit that comes from the molecular graph (logit minus the logit of an all-zero graph "
          f"with the same descriptors). Median share of the logit that is graph: {graph_share:.0%}. The RDKit descriptors include functional-group counts "
          f"(e.g. thiols, esters), so much of the chemistry reaches the model through them, where integrated gradients on the graph can't see it.", "",
          "Occlusion deletes each atom (neighbours get hydrogens; aromatic rings are kekulised first) and recomputes everything, descriptors included. "
          "Deleting a ring atom also breaks the ring, so ring atoms tend to score high together.", "",
          "Examples (occlusion; blue raises the label, orange lowers it): `results/attribution_examples.png`.", ""]
    open(ROOT / "results/attribution.md", "w").write("\n".join(md))
    r.to_csv(ROOT / "results/attribution_hits.csv", index=False)
    print("\n".join(md))
