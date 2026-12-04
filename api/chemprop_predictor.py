"""Chemprop-backed predictor for the API (phase 5).
Loads the tuned ensemble (5 x best.pt, Chemprop D-MPNN + RDKit 2D descriptors) from api/models/chemprop/ and the
precomputed assets from api/chemprop_assets.npz (dataset SMILES, labels, 300-d embeddings, 2D map coordinates),
both written by api/build_chemprop_assets.py.
Predictions: mean of the ensemble's probabilities, with descriptor inputs clipped to +-5 SD (ClipDescriptors). Neighbours: cosine similarity in the learned embedding
(first FFN layer of ensemble member 0), the space compared against fingerprints in phase 4."""
from pathlib import Path
import numpy as np, torch
from chemprop.data import MoleculeDatapoint, MoleculeDataset, collate_batch
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.featurizers.molecule import RDKit2DFeaturizer
from chemprop.models import MPNN
from rdkit import Chem

torch.set_num_threads(max(1, torch.get_num_threads()))
DESC_CLIP = 5.0  # same rule as the baseline's DescriptorScaler

class ClipDescriptors(torch.nn.Module):
    """Clip the scaled RDKit descriptors to +-DESC_CLIP SD before the FFN. Unusual molecules (e.g. perfluorinated) can have
    descriptors >100 SD from the training mean, which drives confident nonsense; clipping improved test ROC-AUC and PR-AUC
    on all 6 split/seeds without retraining (results/descriptor_clip.csv, PLAN.md step 20)."""
    def __init__(self, inner, c=DESC_CLIP):
        super().__init__(); self.inner, self.c = inner, c
    def forward(self, x):
        return self.inner(x).clamp(-self.c, self.c)

def load_models(paths, clip=True):
    models = [MPNN.load_from_file(p, map_location="cpu").eval() for p in paths]
    if clip:
        for m in models: m.X_d_transform = ClipDescriptors(m.X_d_transform)
    return models

class ChempropPredictor:
    def __init__(self, model_dir, assets_path):
        paths = sorted(Path(model_dir).glob("*.pt"))
        if not paths: raise FileNotFoundError(f"no .pt models in {model_dir}")
        self.models = load_models(paths)
        a = np.load(assets_path, allow_pickle=False)
        self.labels, self.smiles = [str(x) for x in a["labels"]], [str(x) for x in a["smiles"]]
        self.true, self.emb, self.xy = a["true"].astype(bool), a["emb"].astype(np.float32), a["xy"].astype(np.float32)
        self.unit = self.emb / np.linalg.norm(self.emb, axis=1, keepdims=True)
        self.index = {s: i for i, s in enumerate(self.smiles)}
        self.name = str(a["name"]); self.metrics = str(a["metrics"])
        self.graph, self.desc = SimpleMoleculeMolGraphFeaturizer(), RDKit2DFeaturizer()

    def _batch(self, smiles_list):
        dps = []
        for s in smiles_list:
            m = Chem.MolFromSmiles(s)
            dps.append(MoleculeDatapoint(mol=m, x_d=np.asarray(self.desc(m), dtype=np.float32)))
        ds = MoleculeDataset(dps, featurizer=self.graph)
        b = collate_batch([ds[i] for i in range(len(ds))])
        return b.bmg, b.V_d, b.X_d

    @torch.no_grad()
    def predict_many(self, smiles_list):
        bmg, V_d, X_d = self._batch(smiles_list)
        return torch.stack([m(bmg, V_d, X_d) for m in self.models]).mean(0).numpy()

    @torch.no_grad()
    def logits_many(self, smiles_list):
        """Ensemble mean of the per-label logits (used for attributions, api/explain.py)."""
        bmg, V_d, X_d = self._batch(smiles_list)
        return torch.stack([m.predictor.ffn(m.fingerprint(bmg, V_d, X_d)) for m in self.models]).mean(0).numpy()

    def predict(self, smiles):
        return self.predict_many([smiles])[0]

    @torch.no_grad()
    def embed_many(self, smiles_list):
        bmg, V_d, X_d = self._batch(smiles_list)
        return self.models[0].encoding(bmg, V_d, X_d, i=1).numpy()

    def embed(self, smiles):
        return self.embed_many([smiles])[0]

    def neighbours(self, smiles, k):
        q = self.embed(smiles); q = q / np.linalg.norm(q)
        sim = self.unit @ q
        order = [i for i in np.argsort(-sim) if self.smiles[i] != smiles][:k]
        return [(self.smiles[i], float(sim[i]), [l for l, y in zip(self.labels, self.true[i]) if y], self.xy[i].tolist())
                for i in order]

    def place(self, smiles, k=10):
        """2D map position: the molecule's own point if it is in the dataset, else the similarity-weighted mean of its k neighbours."""
        if smiles in self.index: return self.xy[self.index[smiles]].tolist(), True
        hits = self.neighbours(smiles, k)
        w = np.array([max(h[1], 0) for h in hits]) + 1e-6
        return (np.array([h[3] for h in hits]) * w[:, None]).sum(0).__truediv__(w.sum()).tolist(), False
