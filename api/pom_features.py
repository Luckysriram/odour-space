"""OpenPOM's graph features with RDKit only (no deepchem), for the served OpenPOM ensemble.
Same as openpom.feat.GraphFeaturizer (openpom 1.0, deepchem one-hot helpers): per atom 134 values
(total valence 0-6, total degree 0-5, total Hs 0-4, formal charge [-1,-2,1,2,0], each with an 'other' slot;
atomic number - 1 in 0-99 plus 'other'; hybridisation SP..SP3D2 plus 'other'); per bond 6 values
(0, single, double, triple, aromatic, in ring), listed for both directions in bond order. Atoms are first renumbered like deepchem's MolecularFeaturizer
(RenumberAtoms with CanonicalRankAtoms), which OpenPOM's featurizer inherits.
Checked equal to OpenPOM's own output for all 4,919 dataset molecules (api/check_pom_features.py)."""
import numpy as np
from rdkit import Chem

VALENCE, DEGREE, NUM_HS, CHARGE, ATOMIC = [0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4], [-1, -2, 1, 2, 0], list(range(100))
HYBRID = ["SP", "SP2", "SP3", "SP3D", "SP3D2"]

def _one_hot(v, allowed):
    out = [0] * (len(allowed) + 1)
    out[allowed.index(v) if v in allowed else -1] = 1
    return out

def atom_features(a):
    return (_one_hot(a.GetTotalValence(), VALENCE) + _one_hot(a.GetTotalDegree(), DEGREE) + _one_hot(a.GetTotalNumHs(), NUM_HS)
            + _one_hot(a.GetFormalCharge(), CHARGE) + _one_hot(a.GetAtomicNum() - 1, ATOMIC) + _one_hot(str(a.GetHybridization()), HYBRID))

def bond_features(b):
    t = b.GetBondType(); B = Chem.rdchem.BondType
    return [0, t == B.SINGLE, t == B.DOUBLE, t == B.TRIPLE, t == B.AROMATIC, b.IsInRing()]

def featurize(smiles):
    """(x [n_atoms, 134], edge_index [2, 2*n_bonds] local, edge_attr [2*n_bonds, 6]) as float32/int64 numpy arrays."""
    m = Chem.MolFromSmiles(smiles)
    m = Chem.RenumberAtoms(m, list(Chem.CanonicalRankAtoms(m)))  # deepchem's MolecularFeaturizer default (ranks passed as the new order)
    x = np.array([atom_features(a) for a in m.GetAtoms()], dtype=np.float32)
    src, dst, ea = [], [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); f = bond_features(b)
        src += [i, j]; dst += [j, i]; ea += [f, f]
    return x, np.array([src, dst], dtype=np.int64).reshape(2, -1), np.array(ea, dtype=np.float32).reshape(-1, 6)
