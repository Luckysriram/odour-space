"""OpenPOM's model rebuilt in plain PyTorch (phase 6, step 24c), because the original needs DGL, whose last GPU builds
stop at PyTorch 2.4 / Python 3.12, which current Colab no longer offers.
Mirrors openpom 1.0 (MPNNPOM + MPNNPOMModel + CustomMultiLabelLoss) layer for layer, with the same parameter names,
so a state_dict from the original loads unchanged; src/pom_equivalence.py checks outputs and loss match the DGL version.
  - dgllife MPNNGNN with OpenPOM's NNConv (sum aggregation, residual): project nodes, then per step
    relu(NNConv) -> GRU, hidden state carried across steps.
  - readout: each atom sums cat(source atom embedding, projected bond features) over its incoming bonds; set2set.
  - FFN with batch norm (hidden 392-392, embedding 256), dropout 0.12, then 138 outputs; prediction = sigmoid(logit).
  - loss: OpenPOM's quirk kept: cross-entropy over the softmax of [1 - logit, logit], weighted per label by
    log(1 + count/max count), summed over labels, averaged over the batch, plus weight_decay * (L1 + L2 norm) of all
    non-bias parameters. Adam, lr 1e-3, batch 128, shuffled.
Inputs are OpenPOM's own features (data/openpom_features.npz, from src/openpom_features.py).
Training: like src/openpom_run.py, EPOCHS epochs per model, the epoch with the best validation macro ROC-AUC is kept.
Usage: python src/pom_torch.py SPLIT SEED [--models 5] [--epochs 62] [--device cuda] [--parallel 5]
       [--hparams '{"lr": 5e-4, "p": 0.2}'] (any of DEFAULT_HP; the rest keep OpenPOM's values)
       [--val-only]  (tuning, step 28: test data is never loaded; writes results/tuning/<name>_<split>_s<seed>.json)"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from score_preds import macro

# OpenPOM's example configuration; --hparams overrides any of these (phase 7, step 28)
DEFAULT_HP = {"d": 100, "edge_hidden": 75, "edge_out": 100, "steps": 5, "ffn_hidden": [392, 392], "ffn_emb": 256, "p": 0.12,
              "lr": 1e-3, "weight_decay": 1e-5, "batch": 128}
MODEL_KEYS = ("d", "edge_hidden", "edge_out", "steps", "ffn_hidden", "ffn_emb", "p")

def build_model(n_tasks, hp=None):
    hp = {**DEFAULT_HP, **(hp or {})}
    return MPNNPOM(n_tasks, **{k: (tuple(hp[k]) if k == "ffn_hidden" else hp[k]) for k in MODEL_KEYS})

# ---------------- graphs ----------------
class Graphs:
    """OpenPOM features for a list of SMILES, held as flat tensors on `device`; batch(idx) builds one disconnected
    graph for those molecules with index operations only (no Python loop per molecule), so batching runs on the GPU."""
    def __init__(self, smiles, path="data/openpom_features.npz", device="cpu"):
        f = np.load(path, allow_pickle=False)
        pos = {s: i for i, s in enumerate(f["smiles"])}
        missing = [s for s in smiles if s not in pos]
        if missing: raise KeyError(f"{len(missing)} SMILES have no OpenPOM features, e.g. {missing[0]}")
        ap, ep = f["atom_ptr"], f["edge_ptr"]
        X, EA, EI = f["x"], f["edge_attr"], f["edge_index"]  # load each array once (indexing f[...] re-reads the whole array)
        sel = [pos[s] for s in smiles]
        x = [X[ap[i]:ap[i + 1]] for i in sel]; ea = [EA[ep[i]:ep[i + 1]] for i in sel]
        ei = [EI[:, ep[i]:ep[i + 1]] for i in sel]
        self.n_atoms = torch.tensor([len(v) for v in x], device=device); self.n_edges = torch.tensor([len(v) for v in ea], device=device)
        self.atom_ptr = torch.cat([torch.zeros(1, dtype=torch.long, device=device), self.n_atoms.cumsum(0)])
        self.edge_ptr = torch.cat([torch.zeros(1, dtype=torch.long, device=device), self.n_edges.cumsum(0)])
        self.x = torch.tensor(np.concatenate(x), dtype=torch.float32, device=device)
        self.ea = torch.tensor(np.concatenate(ea), dtype=torch.float32, device=device)
        self.ei = torch.tensor(np.concatenate(ei, 1), dtype=torch.long, device=device)   # local (per-molecule) atom indices
        self.device = device
    def __len__(self): return len(self.n_atoms)
    @staticmethod
    def _ranges(starts, counts):
        """Concatenation of arange(start, start + count) for each pair, without a Python loop."""
        total = int(counts.sum()); offs = torch.cumsum(counts, 0) - counts
        return starts.repeat_interleave(counts) + torch.arange(total, device=counts.device) - offs.repeat_interleave(counts)
    def batch(self, idx, device=None):
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=self.device)
        na, ne = self.n_atoms[idx], self.n_edges[idx]
        atoms = self._ranges(self.atom_ptr[idx], na); edges = self._ranges(self.edge_ptr[idx], ne)
        new_off = torch.cumsum(na, 0) - na                                             # where each molecule starts in the batch
        ei = self.ei[:, edges] + new_off.repeat_interleave(ne)
        gid = torch.arange(len(idx), device=self.device).repeat_interleave(na)
        return self.x[atoms], ei, self.ea[edges], gid, len(idx)

# ---------------- model ----------------
class NNConv(nn.Module):
    """dgl.nn.NNConv(in=out, edge_func, aggregator 'sum', residual=True, bias=True)."""
    def __init__(self, d, edge_func):
        super().__init__(); self.d, self.edge_func = d, edge_func
        self.res_fc = nn.Identity(); self.bias = nn.Parameter(torch.zeros(d))
    def forward(self, h, ei, ea):
        W = self.edge_func(ea).view(-1, self.d, self.d)                      # (E, in, out)
        m = (h[ei[0]].unsqueeze(-1) * W).sum(1)                             # u_mul_e, then sum over in-dim
        agg = torch.zeros_like(h).index_add_(0, ei[1], m)                   # sum to destination
        return agg + self.res_fc(h) + self.bias

class MPNNGNN(nn.Module):
    def __init__(self, node_in, edge_in, d=100, edge_hidden=75, steps=5):
        super().__init__()
        self.project_node_feats = nn.Sequential(nn.Linear(node_in, d), nn.ReLU())
        self.steps = steps
        self.gnn_layer = NNConv(d, nn.Sequential(nn.Linear(edge_in, edge_hidden), nn.ReLU(), nn.Linear(edge_hidden, d * d)))
        self.gru = nn.GRU(d, d)
    def forward(self, x, ei, ea):
        h = self.project_node_feats(x); hidden = h.unsqueeze(0)
        for _ in range(self.steps):
            h = F.relu(self.gnn_layer(h, ei, ea))
            h, hidden = self.gru(h.unsqueeze(0), hidden); h = h.squeeze(0)
        return h

class Set2Set(nn.Module):
    """dgl.nn.Set2Set."""
    def __init__(self, input_dim, n_iters, n_layers):
        super().__init__(); self.input_dim, self.n_iters, self.n_layers = input_dim, n_iters, n_layers
        self.lstm = nn.LSTM(2 * input_dim, input_dim, n_layers)
    def forward(self, feat, gid, B):
        h = (feat.new_zeros(self.n_layers, B, self.input_dim), feat.new_zeros(self.n_layers, B, self.input_dim))
        q_star = feat.new_zeros(B, 2 * self.input_dim)
        for _ in range(self.n_iters):
            q, h = self.lstm(q_star.unsqueeze(0), h); q = q.view(B, self.input_dim)
            e = (feat * q[gid]).sum(-1)
            emax = torch.full((B,), -torch.inf, device=feat.device).scatter_reduce(0, gid, e, "amax", include_self=True)
            a = torch.exp(e - emax[gid]); a = a / torch.zeros(B, device=feat.device).index_add_(0, gid, a)[gid]
            readout = torch.zeros(B, self.input_dim, device=feat.device).index_add_(0, gid, feat * a.unsqueeze(-1))
            q_star = torch.cat([q, readout], -1)
        return q_star

class FFN(nn.Module):
    """openpom CustomPositionwiseFeedForward with batch_norm=True, dropout_at_input_no_act=False, ReLU."""
    def __init__(self, d_in, hidden, d_out, p):
        super().__init__()
        dims = [d_in] + hidden
        self.linears = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])] + [nn.Linear(dims[-1], d_out)])
        self.dropout_p = nn.ModuleList([nn.Dropout(p) for _ in range(len(self.linears))])
        self.batchnorms = nn.ModuleList([nn.BatchNorm1d(h) for h in hidden])
        self.n = len(self.linears)
    def forward(self, x):
        for i in range(self.n - 2):
            x = self.dropout_p[i](F.relu(self.batchnorms[i](self.linears[i](x))))
        emb = self.linears[self.n - 2](x)
        x = self.dropout_p[self.n - 2](F.relu(self.batchnorms[self.n - 2](emb)))
        return emb, self.linears[-1](x)

class MPNNPOM(nn.Module):
    """OpenPOM's example configuration."""
    def __init__(self, n_tasks, node_in=134, edge_in=6, d=100, edge_hidden=75, edge_out=100, steps=5,
                 s2s_iters=3, s2s_layers=2, ffn_hidden=(392, 392), ffn_emb=256, p=0.12):
        super().__init__()
        self.mpnn = MPNNGNN(node_in, edge_in, d, edge_hidden, steps)
        self.project_edge_feats = nn.Sequential(nn.Linear(edge_in, edge_out), nn.ReLU())
        self.readout_set2set = Set2Set(d + edge_out, s2s_iters, s2s_layers)
        self.ffn = FFN(2 * (d + edge_out), list(ffn_hidden) + [ffn_emb], n_tasks, p)
    def forward(self, x, ei, ea, gid, B):
        h = self.mpnn(x, ei, ea)
        msg = torch.cat([h[ei[0]], self.project_edge_feats(ea)], 1)
        node = torch.zeros(len(h), msg.shape[1], device=h.device).index_add_(0, ei[1], msg)
        emb, logits = self.ffn(self.readout_set2set(node, gid, B))
        return torch.sigmoid(logits), logits, emb

def pom_loss(model, logits, y, imbalance_w, weight_decay=1e-5):
    binary = torch.stack([1 - logits, logits], 1)                               # OpenPOM: [1 - output, output] -> softmax
    ce = F.cross_entropy(binary, y.long(), reduction="none")                    # (B, tasks)
    loss = (ce * imbalance_w).sum(1).mean()
    l1 = sum(p.abs().sum() for n, p in model.named_parameters() if "bias" not in n)
    l2 = sum(p.norm(2) for n, p in model.named_parameters() if "bias" not in n)
    return loss + weight_decay * (l1 + l2)

@torch.no_grad()
def predict(model, graphs, device, bs=256):
    model.eval(); out = []
    for i in range(0, len(graphs), bs):
        out.append(model(*graphs.batch(range(i, min(i + bs, len(graphs))), device))[0].cpu().numpy())
    return np.concatenate(out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("split"); ap.add_argument("seed", type=int)
    ap.add_argument("--models", type=int, default=5); ap.add_argument("--epochs", type=int, default=62)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--name", default="openpom_torch")
    ap.add_argument("--parallel", type=int, default=1, help="train this many ensemble members at once, each in its own process (same recipe, more GPU memory)")
    ap.add_argument("--member", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--save-models", action="store_true", help="also keep each member's best-epoch weights (m<k>.pt) and validation predictions")
    ap.add_argument("--hparams", default="{}", help="JSON overriding DEFAULT_HP")
    ap.add_argument("--val-only", action="store_true", help="tuning: never load test; score the best epoch on validation only")
    a = ap.parse_args(); dev = torch.device(a.device)
    hp = {**DEFAULT_HP, **json.loads(a.hparams)}
    unknown = set(hp) - set(DEFAULT_HP)
    if unknown: sys.exit(f"unknown hyperparameters: {sorted(unknown)}")
    if a.val_only and (a.parallel > 1 or a.models != 1): sys.exit("--val-only trains one model (--models 1, --parallel 1)")
    if a.member is not None and a.parallel > 1: torch.set_num_threads(1)  # parallel members share Colab's 2 CPU cores
    root = f"runs/{a.name}_{a.split}_s{a.seed}"; os.makedirs(root, exist_ok=True)
    if a.parallel > 1 and a.member is None:
        import subprocess
        todo = [k for k in range(a.models) if not os.path.exists(f"{root}/m{k}_test_preds.npy")]
        for i in range(0, len(todo), a.parallel):
            procs = [subprocess.Popen([sys.executable, __file__, a.split, str(a.seed), "--models", str(a.models), "--epochs", str(a.epochs),
                                       "--device", a.device, "--name", a.name, "--parallel", str(a.parallel), "--member", str(k),
                                       "--hparams", a.hparams]
                                      + (["--save-models"] if a.save_models else [])) for k in todo[i:i + a.parallel]]
            codes = [p.wait() for p in procs]
            if any(codes): sys.exit(f"member process failed: exit codes {codes}")
    parts = {p: pd.read_csv(f"data/splits/{a.split}_s{a.seed}_{p}.csv") for p in (("train", "val") if a.val_only else ("train", "val", "test"))}
    labels = [c for c in parts["train"].columns if c != "smiles"]
    G = {p: Graphs(df.smiles.tolist(), device=dev) for p, df in parts.items()}
    Y = {p: df[labels].values.astype(np.float32) for p, df in parts.items()}
    counts = Y["train"].sum(0); w = torch.tensor(np.log1p(counts / counts.max()), dtype=torch.float32, device=dev)
    preds = []
    for k in ([a.member] if a.member is not None else range(a.models)):
        done = f"{root}/m{k}_test_preds.npy"
        if os.path.exists(done) and not a.val_only: preds.append(np.load(done)); print(f"model {k} already trained", flush=True); continue
        torch.manual_seed(100 * a.seed + k); rng = np.random.default_rng(100 * a.seed + k)
        Ytr = torch.from_numpy(Y["train"]).to(dev)
        model = build_model(len(labels), hp).to(dev); opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
        best, best_ep, best_test, t0 = -1, 0, None, time.time()
        for ep in range(1, a.epochs + 1):
            model.train(); order = rng.permutation(len(G["train"]))
            for i in range(0, len(order), hp["batch"]):
                idx = order[i:i + hp["batch"]]
                if len(idx) < 2: continue  # batch norm needs 2+
                _, logits, _ = model(*G["train"].batch(idx, dev))
                loss = pom_loss(model, logits, Ytr[torch.as_tensor(idx, device=dev)], w, hp["weight_decay"])
                opt.zero_grad(); loss.backward(); opt.step()
            pv = predict(model, G["val"], dev); v = macro(Y["val"], pv)[0]
            if v > best:
                best, best_ep, best_pv = v, ep, pv
                if not a.val_only: best_test = predict(model, G["test"], dev)
                if a.save_models:
                    best_state = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
                    best_val = pv
            if ep == 1: print(f"model {k}: epoch 1 took {time.time() - t0:.1f}s", flush=True)
        if a.val_only:
            roc, pr, n = macro(Y["val"], best_pv); os.makedirs("results/tuning", exist_ok=True)
            out = {"model": a.name, "split": a.split, "seed": a.seed, "val_macro_roc_auc": roc, "val_macro_pr_auc": pr,
                   "labels_scored": n, "best_epoch": best_ep, "epochs": a.epochs, "seconds": round(time.time() - t0), "hparams": hp}
            json.dump(out, open(f"results/tuning/{a.name}_{a.split}_s{a.seed}.json", "w"), indent=2); print(json.dumps(out)); return
        if a.save_models:
            torch.save({"state_dict": best_state, "labels": labels, "epoch": best_ep, "val_roc": best,
                        "hparams": hp, "config": "OpenPOM example configuration (DEFAULT_HP in src/pom_torch.py) unless hparams says otherwise"},
                       f"{root}/m{k}.pt")
            np.save(f"{root}/m{k}_val_preds.npy", best_val)
        np.save(done, best_test); preds.append(best_test)
        print(f"model {k} done: best val ROC {best:.4f} at epoch {best_ep}, {time.time() - t0:.0f}s", flush=True)
    if a.member is not None: return
    P = np.mean(preds, 0)
    if a.save_models:  # ensemble validation predictions, for choosing blend weights (phase 7, step 27)
        V = np.mean([np.load(f"{root}/m{k}_val_preds.npy") for k in range(a.models)], 0)
        pd.concat([parts["val"][["smiles"]].reset_index(drop=True), pd.DataFrame(V, columns=labels)], axis=1).to_csv(
            f"results/{a.name}_{a.split}_s{a.seed}_val_preds.csv", index=False)
    pd.concat([parts["test"][["smiles"]].reset_index(drop=True), pd.DataFrame(P, columns=labels)], axis=1).to_csv(
        f"results/{a.name}_{a.split}_s{a.seed}_preds.csv", index=False)
    roc, pr, n = macro(Y["test"], P)
    out = {"model": a.name, "split": a.split, "seed": a.seed, "macro_roc_auc": roc, "macro_pr_auc": pr, "labels_scored": n,
           "ensemble": len(preds), "epochs": a.epochs, "hparams": hp,
           "note": "OpenPOM's model rebuilt in plain PyTorch (src/pom_torch.py), checked against the DGL original by src/pom_equivalence.py"}
    json.dump(out, open(f"results/{a.name}_{a.split}_s{a.seed}.json", "w"), indent=2); print(json.dumps(out))

if __name__ == "__main__":
    main()
