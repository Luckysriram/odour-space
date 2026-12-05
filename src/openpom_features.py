"""Export OpenPOM's own graph features (openpom.feat.GraphFeaturizer: 134 atom features, 6 bond features, both edge
directions) for every molecule in data/clean.csv, so the plain-PyTorch rebuild (src/pom_torch.py) uses exactly the same
inputs without needing deepchem/DGL. Run in the OpenPOM environment (see src/openpom_run.py).
Writes data/openpom_features.npz: smiles, atom_ptr, x (int8), edge_ptr, edge_index (local), edge_attr (int8).
Usage: python src/openpom_features.py"""
import numpy as np, pandas as pd
from openpom.feat.graph_featurizer import GraphFeaturizer
df = pd.read_csv("data/clean.csv")
G = GraphFeaturizer().featurize(df.smiles.tolist())
assert all(hasattr(g, "node_features") for g in G)
atom_ptr = np.cumsum([0] + [len(g.node_features) for g in G]); edge_ptr = np.cumsum([0] + [g.edge_index.shape[1] for g in G])
np.savez_compressed("data/openpom_features.npz", smiles=np.array(df.smiles.tolist(), dtype=str),
                    atom_ptr=atom_ptr, x=np.concatenate([g.node_features for g in G]).astype(np.int8),
                    edge_ptr=edge_ptr, edge_index=np.concatenate([g.edge_index for g in G], 1).astype(np.int32),
                    edge_attr=np.concatenate([g.edge_features.reshape(-1, 6) for g in G]).astype(np.int8))
print(len(G), "molecules,", atom_ptr[-1], "atoms,", edge_ptr[-1], "directed edges; atom features", G[0].node_features.shape[1])
