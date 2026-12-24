"""Served model since phase 7 step 27: a weighted blend of four ensembles, weights chosen on validation (src/blend.py):
  Chemprop (tuned, descriptor inputs clipped)  0.1    api/models/chemprop
  Chemprop + 23 3D shape descriptors           0.3    api/models/chemprop_shape   (not clipped, as evaluated)
  CheMeleon (pretrained, fine-tuned)           0.5    api/models/chemeleon        (weights stored in float16)
  OpenPOM (rebuilt in PyTorch)                 0.1    api/models/openpom
all trained on random_s0 train, then one increasing Platt map fitted on random_s0 validation (api/build_blend.py), which
keeps every label's ranking. On the test sets (3 seeds per split) the blend scored 0.891 / 0.387 (random) and
0.807 / 0.215 (scaffold) ROC / PR-AUC (results/blend.md).
Neighbours, the map and the embedding stay Chemprop's."""
import json, sys
from pathlib import Path
import numpy as np, torch
from chemprop.data import MoleculeDatapoint, MoleculeDataset, collate_batch
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer, MultiHotAtomFeaturizer
from chemprop.featurizers.molecule import RDKit2DFeaturizer
from chemprop.models import MPNN
from rdkit import Chem
ROOT = Path(__file__).resolve().parents[1]
from api.shape_cache import shape_descriptors

def _load(paths):
    models = []
    for p in paths:
        m = MPNN.load_from_file(p, map_location="cpu").float().eval(); models.append(m)
    if not models: raise FileNotFoundError("no models")
    return models

class ChempropShapeEnsemble:
    """Chemprop + shape: x_d = [23 shape descriptors, then the 217 RDKit 2D descriptors] (chemprop's CLI order)."""
    def __init__(self, model_dir):
        self.models = _load(sorted(Path(model_dir).glob("*.pt")))
        meta = json.load(open(Path(model_dir) / "meta.json"))
        self.median = np.asarray(meta["shape_train_median"], np.float32)
        self.graph, self.desc = SimpleMoleculeMolGraphFeaturizer(), RDKit2DFeaturizer()
    @torch.no_grad()
    def predict_many(self, smiles_list):
        dps = []
        for s in smiles_list:
            m = Chem.MolFromSmiles(s); sh = shape_descriptors(s)
            sh = self.median if sh is None else np.where(np.isnan(sh), self.median, sh)
            dps.append(MoleculeDatapoint(mol=m, x_d=np.concatenate([sh, np.asarray(self.desc(m), np.float32)])))
        ds = MoleculeDataset(dps, featurizer=self.graph); b = collate_batch([ds[i] for i in range(len(ds))])
        return torch.stack([m(b.bmg, b.V_d, b.X_d) for m in self.models]).mean(0).numpy()

class CheMeleonEnsemble:
    """CheMeleon fine-tuned: V2 multi-hot atom features, no extra descriptors."""
    def __init__(self, model_dir):
        self.models = _load(sorted(Path(model_dir).glob("*.pt")))
        self.graph = SimpleMoleculeMolGraphFeaturizer(atom_featurizer=MultiHotAtomFeaturizer.v2())
    @torch.no_grad()
    def predict_many(self, smiles_list):
        ds = MoleculeDataset([MoleculeDatapoint(mol=Chem.MolFromSmiles(s)) for s in smiles_list], featurizer=self.graph)
        b = collate_batch([ds[i] for i in range(len(ds))])
        return torch.stack([m(b.bmg, b.V_d, b.X_d) for m in self.models]).mean(0).numpy()

class BlendPredictor:
    """Same interface as ChempropPredictor; probabilities are the calibrated weighted blend."""
    def __init__(self, chemprop, models_dir, name="blend4-v1", metrics=None):
        from api.combined_predictor import OpenPOMEnsemble
        meta = json.load(open(Path(models_dir) / "blend.json"))
        self.weights = meta["weights"]; c = meta.get("calibration")
        self.calib = (c["a"], c["b"]) if c else None
        self.parts = {"chemprop": chemprop, "shape": ChempropShapeEnsemble(Path(models_dir) / "chemprop_shape"),
                      "chemeleon": CheMeleonEnsemble(Path(models_dir) / "chemeleon"),
                      "openpom": OpenPOMEnsemble(Path(models_dir) / "openpom", chemprop.labels)}
        self.cp = chemprop
        for a in ("labels", "smiles", "true", "emb", "xy", "unit", "index"): setattr(self, a, getattr(chemprop, a))
        self.models = chemprop.models
        self.name = name; self.metrics = metrics or meta.get("metrics") or chemprop.metrics

    def predict_parts(self, smiles_list):
        return {k: p.predict_many(smiles_list) for k, p in self.parts.items() if self.weights.get(k, 0) > 0}

    def predict_many(self, smiles_list):
        return self.combine(self.predict_parts(smiles_list))

    def combine(self, parts):
        """Reuse component predictions for diagnostics without a second inference pass."""
        p = sum(self.weights[k] * v for k, v in parts.items())
        if self.calib is None: return p
        p = np.clip(p, 1e-7, 1 - 1e-7); a, b = self.calib
        return 1 / (1 + np.exp(-(a * np.log(p / (1 - p)) + b)))

    def predict(self, smiles): return self.predict_many([smiles])[0]
    def logits_many(self, smiles_list):
        p = np.clip(self.predict_many(smiles_list), 1e-7, 1 - 1e-7); return np.log(p / (1 - p))
    def embed_many(self, smiles_list): return self.cp.embed_many(smiles_list)
    def embed(self, smiles): return self.cp.embed(smiles)
    def neighbours(self, smiles, k): return self.cp.neighbours(smiles, k)
    def place(self, smiles, k=10): return self.cp.place(smiles, k)
