"""One cached 3D shape calculation per molecule, shared by the blend's Chemprop + shape half and the intensity /
pleasantness estimate (conformers are the slow part of a request)."""
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shape3d import describe

@lru_cache(maxsize=2048)
def shape_descriptors(smiles):
    """23 shape descriptors averaged over up to 5 conformers (src/shape3d.py settings and seed); None if embedding fails."""
    s = describe(smiles, 5)[0]
    return None if s is None else np.asarray(s, np.float32)
