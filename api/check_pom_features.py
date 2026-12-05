"""Check api/pom_features.py against OpenPOM's own features (data/openpom_features.npz, from src/openpom_features.py).
Usage: python api/check_pom_features.py"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from api.pom_features import featurize
f = np.load(ROOT / "data/openpom_features.npz"); ap, ep = f["atom_ptr"], f["edge_ptr"]; X, EI, EA = f["x"], f["edge_index"], f["edge_attr"]
bad = 0
for i, s in enumerate(f["smiles"]):
    x, ei, ea = featurize(str(s))
    ok = (np.array_equal(x, X[ap[i]:ap[i + 1]]) and np.array_equal(ei, EI[:, ep[i]:ep[i + 1]]) and np.array_equal(ea, EA[ep[i]:ep[i + 1]]))
    bad += not ok
    if not ok and bad <= 3: print("mismatch:", s)
print(f"{len(f['smiles']) - bad} of {len(f['smiles'])} molecules identical")
sys.exit(1 if bad else 0)
