"""Check that src/pom_torch.py computes exactly what OpenPOM (DGL) computes: build OpenPOM's MPNNPOMModel with the example
configuration, load its weights into the rebuild (strict: every parameter name and shape must match), then compare
predicted probabilities, embeddings and the full training loss (incl. regularisation) on molecules from data/clean.csv,
in eval mode and, for the loss, in train mode with dropout off. Run in the OpenPOM environment.
Writes results/pom_equivalence.json.  Usage: python src/pom_equivalence.py"""
import json, sys, os
import numpy as np, pandas as pd, torch, dgl
sys.path.insert(0, os.path.dirname(__file__))
from openpom.feat.graph_featurizer import GraphFeaturizer, GraphConvConstants
from openpom.models.mpnn_pom import MPNNPOMModel
from pom_torch import MPNNPOM, Graphs, pom_loss

df = pd.read_csv("data/clean.csv"); labels = [c for c in df.columns if c != "smiles"]
rng = np.random.default_rng(0); idx = np.sort(rng.choice(len(df), 64, replace=False))
smiles = df.smiles.values[idx].tolist(); Y = df[labels].values[idx].astype(np.float32)
counts = df[labels].values.sum(0); ratios = (counts / counts.max()).tolist()
torch.manual_seed(0)
ref = MPNNPOMModel(n_tasks=len(labels), batch_size=128, learning_rate=0.001, class_imbalance_ratio=ratios, loss_aggr_type="sum",
                   node_out_feats=100, edge_hidden_feats=75, edge_out_feats=100, num_step_message_passing=5, mpnn_residual=True,
                   message_aggregator_type="sum", mode="classification", number_atom_features=GraphConvConstants.ATOM_FDIM,
                   number_bond_features=GraphConvConstants.BOND_FDIM, n_classes=1, readout_type="set2set", num_step_set2set=3,
                   num_layer_set2set=2, ffn_hidden_list=[392, 392], ffn_embeddings=256, ffn_activation="relu", ffn_dropout_p=0.12,
                   ffn_dropout_at_input_no_act=False, weight_decay=1e-5, self_loop=False, optimizer_name="adam", device_name="cpu")
mine = MPNNPOM(len(labels))
missing = mine.load_state_dict(ref.model.state_dict(), strict=True)
g = dgl.batch([x.to_dgl_graph(self_loop=False) for x in GraphFeaturizer().featurize(smiles)])
batch = Graphs(smiles).batch(range(len(smiles)), "cpu")
out = {}
for mode in ("eval", "train_no_dropout"):
    for m in (ref.model, mine):
        m.train(mode != "eval")
        for mod in m.modules():
            if isinstance(mod, torch.nn.Dropout): mod.p = 0.0
    with torch.no_grad():
        p_ref, l_ref, e_ref = ref.model(g)
        p_me, l_me, e_me = mine(*batch)
        y = torch.from_numpy(Y)
        loss_ref = ref._loss_fn([l_ref], [y], [torch.ones_like(y)])
        loss_me = pom_loss(mine, l_me.squeeze(-1) if l_me.dim() == 3 else l_me, y, torch.log1p(torch.tensor(ratios)))
    out[mode] = {"max_abs_diff_probability": float((p_ref - p_me).abs().max()), "max_abs_diff_embedding": float((e_ref - e_me).abs().max()),
                 "loss_openpom": float(loss_ref), "loss_rebuild": float(loss_me)}
out["parameters"] = sum(p.numel() for p in mine.parameters()); out["molecules"] = len(smiles)
json.dump(out, open("results/pom_equivalence.json", "w"), indent=2); print(json.dumps(out, indent=2))
