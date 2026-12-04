"""Smell search and substitutes over the 4,919 known molecules (phase 6, steps 22-23; evaluated in src/smell_search.py).
Search: molecules whose recorded labels satisfy the query come first; every molecule is ranked by the joint predicted
probability of the query (product of p for wanted labels and 1-p for unwanted ones), from the served Chemprop ensemble
(api/search_assets.npz). On unseen molecules, that ranking's precision@10 was 0.45 for one label (base rate 0.04).
Substitutes: known molecules below a Tanimoto cap to the query, ranked by IDF-weighted cosine between the query's
predicted profile and each candidate's recorded labels. That beat predicted-vs-predicted profiles, the learned
embedding and structural similarity on unseen molecules (label Jaccard 0.29 vs 0.22, 0.20 and 0.15 at Tanimoto < 0.4)."""
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

class SmellIndex:
    def __init__(self, assets_path, search_path):
        a, s = np.load(assets_path, allow_pickle=False), np.load(search_path, allow_pickle=False)
        self.smiles, self.labels = [str(x) for x in a["smiles"]], [str(x) for x in a["labels"]]
        self.Y, self.P = a["true"].astype(bool), s["P"].astype(np.float32)
        self.xy = a["xy"].astype(np.float32) if "xy" in a else None
        idf = np.log(len(self.Y) / (self.Y.sum(0) + 1)); self.idf = idf
        W = self.Y * idf; self.Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.fps = [self.gen.GetFingerprint(Chem.MolFromSmiles(x)) for x in self.smiles]
        self.col = {l: j for j, l in enumerate(self.labels)}

    def recorded(self, i):
        return [l for l, y in zip(self.labels, self.Y[i]) if y]

    def search(self, include, exclude, k=20, recorded_only=False):
        inc, exc = [self.col[l] for l in include], [self.col[l] for l in exclude]
        score = np.log(self.P[:, inc] + 1e-6).sum(1) + np.log(1 - self.P[:, exc] + 1e-6).sum(1)
        match = self.Y[:, inc].all(1) & ~self.Y[:, exc].any(1)
        order = np.lexsort((-score, ~match))  # recorded matches first, then by predicted score
        if recorded_only: order = order[match[order]]
        return int(match.sum()), [{"smiles": self.smiles[i], "recorded_match": bool(match[i]), "predicted": round(float(np.exp(score[i])), 4),
                                   "labels": self.recorded(i), "xy": self.xy[i].tolist() if self.xy is not None else None} for i in order[:k]]

    def substitutes(self, smiles, profile, k=10, max_similarity=0.4, likely_threshold=0.25):
        q = profile * self.idf; q = q / (np.linalg.norm(q) + 1e-9)
        odour = self.Wn @ q
        tan = np.array(DataStructs.BulkTanimotoSimilarity(self.gen.GetFingerprint(Chem.MolFromSmiles(smiles)), self.fps))
        ok = np.flatnonzero((tan < max_similarity) & (np.array(self.smiles) != smiles))
        top = ok[np.argsort(-odour[ok])[:k]]
        likely = set(np.flatnonzero(profile >= likely_threshold))  # "shared" = recorded labels the query is predicted likely to have
        return [{"smiles": self.smiles[i], "odour_similarity": round(float(odour[i]), 3), "structure_similarity": round(float(tan[i]), 3),
                 "labels": self.recorded(i), "shared": [self.labels[j] for j in np.flatnonzero(self.Y[i]) if j in likely],
                 "xy": self.xy[i].tolist() if self.xy is not None else None} for i in top]
