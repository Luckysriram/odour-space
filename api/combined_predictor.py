"""Served model since phase 6 step 24: the 50/50 average of the tuned Chemprop ensemble (descriptor inputs clipped) and
an OpenPOM ensemble (OpenPOM's architecture rebuilt in PyTorch, src/pom_torch.py), both trained on random_s0 train.
On the test sets (3 seeds per split) the average scored 0.889 / 0.384 (random) and 0.798 / 0.205 (scaffold) ROC / PR-AUC,
against 0.879 / 0.361 and 0.798 / 0.188 for Chemprop alone (results/combine_models.md).
The average then goes through one increasing Platt map fitted on validation, because OpenPOM's raw probabilities run high;
that keeps every label's ranking (so the scores above) and makes the displayed probabilities honest.
Neighbours, the map and the embedding stay Chemprop's (the learned space checked in phase 4)."""
import sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pom_torch import build_model
from api.pom_features import featurize

class OpenPOMEnsemble:
    def __init__(self, model_dir, labels):
        paths = sorted(Path(model_dir).glob("m*.pt"))
        if not paths: raise FileNotFoundError(f"no OpenPOM models in {model_dir}")
        self.models = []
        for p in paths:
            d = torch.load(p, map_location="cpu", weights_only=False)
            if list(d["labels"]) != list(labels): raise ValueError(f"{p}: label order differs from the Chemprop model")
            m = build_model(len(labels), d.get("hparams")); m.load_state_dict(d["state_dict"]); self.models.append(m.eval())

    @staticmethod
    def _batch(smiles_list):
        xs, eis, eas, gid, off = [], [], [], [], 0
        for k, s in enumerate(smiles_list):
            x, ei, ea = featurize(s)
            xs.append(x); eis.append(ei + off); eas.append(ea); gid.append(np.full(len(x), k)); off += len(x)
        return (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(eis, 1)), torch.from_numpy(np.concatenate(eas)),
                torch.from_numpy(np.concatenate(gid)).long(), len(smiles_list))

    @torch.no_grad()
    def predict_many(self, smiles_list):
        b = self._batch(smiles_list)
        return torch.stack([m(*b)[0] for m in self.models]).mean(0).numpy()

class CombinedPredictor:
    """Same interface as ChempropPredictor; probabilities are the mean of the two ensembles."""
    def __init__(self, chemprop, pom_dir, name="chemprop+openpom-avg-v1", metrics=None):
        import json
        self.cp = chemprop; self.pom = OpenPOMEnsemble(pom_dir, chemprop.labels)
        meta = Path(pom_dir) / "meta.json"
        c = json.load(open(meta)).get("calibration") if meta.exists() else None
        self.calib = (c["a"], c["b"]) if c else None  # Platt map fitted on validation (api/build_openpom_models.py)
        for a in ("labels", "smiles", "true", "emb", "xy", "unit", "index"): setattr(self, a, getattr(chemprop, a))
        self.models = chemprop.models  # Chemprop half (used by api/explain.py integrated gradients only)
        self.name = name; self.metrics = metrics or chemprop.metrics

    def predict_many(self, smiles_list):
        p = (self.cp.predict_many(smiles_list) + self.pom.predict_many(smiles_list)) / 2
        if self.calib is None: return p
        p = np.clip(p, 1e-7, 1 - 1e-7); a, b = self.calib
        return 1 / (1 + np.exp(-(a * np.log(p / (1 - p)) + b)))

    def predict(self, smiles):
        return self.predict_many([smiles])[0]

    def logits_many(self, smiles_list):
        p = np.clip(self.predict_many(smiles_list), 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    def embed_many(self, smiles_list): return self.cp.embed_many(smiles_list)
    def embed(self, smiles): return self.cp.embed(smiles)
    def neighbours(self, smiles, k): return self.cp.neighbours(smiles, k)
    def place(self, smiles, k=10): return self.cp.place(smiles, k)
