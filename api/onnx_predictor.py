"""CPU inference for the exported blend. Requires RDKit, NumPy and ONNX Runtime."""
from pathlib import Path
import json

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from api.pom_features import featurize, _one_hot
from api.shape_cache import shape_descriptors


def atom_v2(a):
    """Chemprop 2.3.1 MultiHotAtomFeaturizer.v2 layout."""
    return (_one_hot(a.GetAtomicNum(), [*range(1, 37), 53])
            + _one_hot(a.GetTotalDegree(), range(6))
            + _one_hot(a.GetFormalCharge(), [-1, -2, 1, 2, 0])
            + _one_hot(int(a.GetChiralTag()), range(4))
            + _one_hot(a.GetTotalNumHs(), range(5))
            + _one_hot(str(a.GetHybridization()), ["S", "SP", "SP2", "SP2D", "SP3", "SP3D", "SP3D2"])
            + [a.GetIsAromatic(), 0.01 * a.GetMass()])


def incoming(destinations, n):
    """Index incoming bonds by atom. The extra row at index E is zero padding."""
    rows = [[] for _ in range(n)]
    for index, dst in enumerate(destinations):
        rows[dst].append(index)
    width = max(1, max(map(len, rows)))
    return np.asarray([row + [len(destinations)] * (width - len(row)) for row in rows], np.int64)


def features(smiles):
    """Pack canonical SMILES as disconnected graphs in both trained atom orders."""
    if not len(smiles):
        raise ValueError("Empty molecule batch")
    atoms, bonds, edges, pom_atoms, pom_bonds, pom_edges = [], [], [], [], [], []
    ids, descriptors, shapes = [], [], []
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid SMILES at row {i}")
        off = len(atoms)
        atoms.extend(atom_v2(a) for a in mol.GetAtoms())
        ids.extend([i] * mol.GetNumAtoms())
        for b in mol.GetBonds():
            u, v = off + b.GetBeginAtomIdx(), off + b.GetEndAtomIdx()
            edges.extend([(u, v), (v, u)])
            bond = ([0] + [str(b.GetBondType()) == t for t in ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")]
                    + [b.GetIsConjugated(), b.IsInRing()] + _one_hot(int(b.GetStereo()), range(6)))
            bonds.extend([bond, bond])
        x, ei, ea = featurize(s)
        pom_atoms.append(x)
        pom_edges.append(ei + off)
        pom_bonds.append(ea)
        descriptors.append([0 if name == "SPS" and not mol.GetNumHeavyAtoms() else fn(mol)
                            for name, fn in Descriptors.descList])
        sh = shape_descriptors(s)
        shapes.append(np.full(23, np.nan) if sh is None else sh)
    edges = np.asarray(edges, np.int64).reshape(-1, 2).T
    pom_edges = np.concatenate(pom_edges, axis=1)
    return dict(atoms=np.asarray(atoms, np.float32), bonds=np.asarray(bonds, np.float32).reshape(-1, 14),
                sources=edges[0], neighbours=incoming(edges[1], len(atoms)),
                reverse=np.arange(len(bonds), dtype=np.int64) ^ 1,
                membership=(np.arange(len(smiles))[:, None] == np.asarray(ids)).astype(np.float32),
                descriptors=np.nan_to_num(np.asarray(descriptors, np.float32), nan=0),
                shapes=np.asarray(shapes, np.float32), pom_atoms=np.concatenate(pom_atoms),
                pom_sources=pom_edges[0], pom_neighbours=incoming(pom_edges[1], len(atoms)), pom_bonds=np.concatenate(pom_bonds))


class OnnxPredictor:
    def __init__(self, path, threads=2):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(Path(path)), options, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.labels = json.loads(meta["labels"])
        if json.loads(meta["descriptors"]) != [name for name, _ in Descriptors.descList]:
            raise ValueError("RDKit descriptor order differs from export")

    def predict_many(self, smiles):
        return self.session.run(["probabilities"], features(smiles))[0]

    def predict(self, smiles):
        return self.predict_many([smiles])[0]
