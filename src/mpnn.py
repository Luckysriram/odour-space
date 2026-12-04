"""Phase 3 step 3: a small hand-written MPNN (PyTorch Geometric, GINEConv), trained on the saved splits.
- atom features: element, degree, formal charge, total H count, aromaticity, hybridisation, chirality tag
- bond features: type, conjugation, ring membership
- L GINEConv layers with residuals + batch norm, sum readout, 2-layer MLP head
- BCEWithLogitsLoss with pos_weight = negatives/positives per label (from train)
- early stopping on validation macro ROC-AUC; an ensemble of --ensemble models with different seeds
Writes results/mpnn_<split>_s<seed>_preds.csv and results/mpnn_<split>_s<seed>.json (same schema as score_preds.py).
Usage: python src/mpnn.py --split random --seed 0 [--ensemble 5 --epochs 100 --hidden 256 --layers 4 --dropout 0.1]"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from rdkit import Chem, RDLogger
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_add_pool
from baseline import load_split
from score_preds import macro
RDLogger.DisableLog("rdApp.*")

ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "Si", "B", "Se", "Na", "K"]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D]
CHIRAL = [Chem.ChiralType.CHI_UNSPECIFIED, Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]

def onehot(x, choices):  # last slot = "other"
    v = [0.0] * (len(choices) + 1); v[choices.index(x) if x in choices else -1] = 1.0; return v

def atom_features(a):
    return (onehot(a.GetSymbol(), ELEMENTS) + onehot(min(a.GetDegree(), 5), list(range(6)))
            + onehot(a.GetFormalCharge(), [-1, 0, 1]) + onehot(min(a.GetTotalNumHs(), 4), list(range(5)))
            + [float(a.GetIsAromatic())] + onehot(a.GetHybridization(), HYB) + onehot(a.GetChiralTag(), CHIRAL)
            + [a.GetMass() / 100])

def bond_features(b):
    return onehot(b.GetBondType(), BONDS) + [float(b.GetIsConjugated()), float(b.IsInRing())]

def graph(smiles, y=None):
    m = Chem.MolFromSmiles(smiles)
    x = torch.tensor([atom_features(a) for a in m.GetAtoms()], dtype=torch.float)
    src, dst, ef = [], [], []
    for b in m.GetBonds():
        i, j, f = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), bond_features(b)
        src += [i, j]; dst += [j, i]; ef += [f, f]
    n_bf = len(BONDS) + 3
    ei = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros((2, 0), dtype=torch.long)
    ea = torch.tensor(ef, dtype=torch.float) if ef else torch.zeros((0, n_bf))
    d = Data(x=x, edge_index=ei, edge_attr=ea)
    if y is not None: d.y = torch.tensor(y, dtype=torch.float).unsqueeze(0)
    return d

class MPNN(nn.Module):
    def __init__(self, n_atom, n_bond, n_out, hidden=256, layers=4, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(n_atom, hidden)
        self.convs = nn.ModuleList([GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                                             edge_dim=n_bond) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))
    def embed_graph(self, d):
        h = self.embed(d.x)
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.drop(torch.relu(norm(conv(h, d.edge_index, d.edge_attr))))
        return global_add_pool(h, d.batch)
    def forward(self, d):
        return self.head(self.embed_graph(d))

@torch.no_grad()
def predict(model, loader):
    model.eval(); return torch.cat([torch.sigmoid(model(b)) for b in loader]).numpy()

def train_one(tr_g, va_g, Yva, pos_weight, n_out, a, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MPNN(tr_g[0].x.shape[1], tr_g[0].edge_attr.shape[1] if tr_g[0].edge_attr.numel() else len(BONDS) + 3,
                 n_out, a.hidden, a.layers, a.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    tr_l = DataLoader(tr_g, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(seed))
    va_l = DataLoader(va_g, batch_size=256)
    best, best_state, bad = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        for b in tr_l:
            opt.zero_grad(); loss_fn(model(b), b.y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        roc = macro(Yva, predict(model, va_l))[0]; sched.step(roc)
        if roc > best + 1e-4: best, best_state, bad = roc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else: bad += 1
        if bad >= a.patience: break
    model.load_state_dict(best_state)
    return model, best, ep + 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="random"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ensemble", type=int, default=5); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15); ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4); ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--name", default="mpnn"); ap.add_argument("--no-test", action="store_true", help="validation only (for tuning)")
    a = ap.parse_args()
    (tr, va, te), labels = load_split(a.split, a.seed)
    Ytr, Yva, Yte = tr[labels].values, va[labels].values, te[labels].values
    tr_g = [graph(s, y) for s, y in zip(tr.smiles, Ytr)]
    va_g, te_g = [graph(s) for s in va.smiles], [graph(s) for s in te.smiles]
    pos = Ytr.sum(0); pos_weight = torch.tensor((len(Ytr) - pos) / np.maximum(pos, 1), dtype=torch.float)
    t = time.time(); Pva, Pte = [], []
    os.makedirs(f"runs/{a.name}_{a.split}_s{a.seed}", exist_ok=True)
    for k in range(a.ensemble):
        model, best, n_ep = train_one(tr_g, va_g, Yva, pos_weight, len(labels), a, seed=1000 * a.seed + k)
        torch.save({"state": model.state_dict(), "args": vars(a), "labels": labels}, f"runs/{a.name}_{a.split}_s{a.seed}/model_{k}.pt")
        Pva.append(predict(model, DataLoader(va_g, batch_size=256))); Pte.append(predict(model, DataLoader(te_g, batch_size=256)))
        print(f"model {k}: best val roc {best:.4f} after {n_ep} epochs ({time.time() - t:.0f}s)", flush=True)
    val_roc, val_pr, _ = macro(Yva, np.mean(Pva, 0))
    out = {"model": a.name, "split": a.split, "seed": a.seed, "val_macro_roc_auc": val_roc, "val_macro_pr_auc": val_pr,
           "ensemble": a.ensemble, "hidden": a.hidden, "layers": a.layers, "dropout": a.dropout, "train_s": round(time.time() - t)}
    if a.no_test:
        print(json.dumps(out)); raise SystemExit
    P = np.mean(Pte, 0)
    pd.concat([te[["smiles"]].reset_index(drop=True), pd.DataFrame(P, columns=labels)], axis=1).to_csv(
        f"results/{a.name}_{a.split}_s{a.seed}_preds.csv", index=False)
    roc, pr, n = macro(Yte, P)
    out.update({"macro_roc_auc": roc, "macro_pr_auc": pr, "labels_scored": n, "n_train": len(tr), "n_test": len(te)})
    json.dump(out, open(f"results/{a.name}_{a.split}_s{a.seed}.json", "w"), indent=2); print(json.dumps(out))
