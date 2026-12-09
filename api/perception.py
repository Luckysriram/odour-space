"""Intensity and pleasantness estimates (phase 7, step 29): ridge on fingerprints, RDKit 2D descriptors, 3D shape and a
138-label odour profile, trained on the Keller 2016 panel (api/build_perception.py). Rough: cross-validated r about 0.6,
i.e. they explain about a third of the variation between molecules."""
import sys
from pathlib import Path
import joblib, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from baseline import featurize, descriptors
from api.shape_cache import shape_descriptors

class Perception:
    def __init__(self, path):
        self.b = joblib.load(path)
    def __call__(self, smiles):
        b = self.b; D = descriptors([smiles]); fp = featurize([smiles])
        shape = shape_descriptors(smiles)
        shape = np.zeros((1, len(b["shape_scaler"].med))) * np.nan if shape is None else np.asarray(shape, float)[None]
        P = np.clip(b["profile"].predict_proba(np.hstack([fp, b["gs_scaler"].transform(D)])), 1e-4, 1 - 1e-4)
        X = np.hstack([fp, b["keller_scaler"].transform(D), b["shape_scaler"].transform(shape), np.log(P / (1 - P))])
        out = {}
        for t, m in b["models"].items():
            v = float(np.clip(m["ridge"].predict(X)[0], 0, 100))
            out[t] = {"value": round(v, 1), "panel_mean": round(m["mean"], 1), "panel_sd": round(m["sd"], 1), "cv_r": round(m["cv_r"], 2)}
        out["scale"] = "0-100, Keller & Vosshall 2016 panel (55 people); intensity at 1/1000 dilution in paraffin oil"
        return out
