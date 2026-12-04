"""Phase 6, step 24c: OpenPOM (Lee et al. 2023, principal odour map; github.com/ARY2260/openpom) on our exact splits.
Needs its own environment: Python 3.12, torch 2.2.1 (CPU), dgl 2.1.0 (PyPI), deepchem 2.8, openpom 1.0, numpy<2,
torchdata 0.7.1, pydantic<2, pyyaml (see colab/README or PLAN.md step 24).
Recipe: OpenPOM's example configuration (MPNN, set2set readout, FFN 392-392, embedding 256, dropout 0.12, Adam lr 1e-3,
weight decay 1e-5, batch 128, class-imbalance-weighted loss), fixed in advance. Each model trains EPOCHS epochs; the
epoch with the best validation macro ROC-AUC is kept (as in OpenPOM's own CV script). The ensemble averages N models.
Writes results/openpom_{split}_s{seed}_preds.csv and .json (same metrics as every other model).
Usage: python src/openpom_run.py SPLIT SEED [--models 5] [--epochs 62]"""
import argparse, json, os, shutil, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from score_preds import macro

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("split"); ap.add_argument("seed", type=int)
    ap.add_argument("--models", type=int, default=5); ap.add_argument("--epochs", type=int, default=62)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    import deepchem as dc, torch
    from openpom.feat.graph_featurizer import GraphFeaturizer, GraphConvConstants
    from openpom.models.mpnn_pom import MPNNPOMModel
    from openpom.utils.data_utils import get_class_imbalance_ratio
    root = f"runs/openpom_{a.split}_s{a.seed}"; os.makedirs(root, exist_ok=True)
    parts = {p: pd.read_csv(f"data/splits/{a.split}_s{a.seed}_{p}.csv") for p in ("train", "val", "test")}
    labels = [c for c in parts["train"].columns if c != "smiles"]
    feat = GraphFeaturizer()
    ds = {}
    for p, df in parts.items():
        X = feat.featurize(df.smiles.tolist())
        assert all(hasattr(x, "node_features") for x in X), f"featurisation failed in {p}"
        ds[p] = dc.data.NumpyDataset(X, df[labels].values.astype(np.float32), ids=df.smiles.values)
    ratios = get_class_imbalance_ratio(ds["train"])
    preds = []
    for k in range(a.models):
        out = f"{root}/m{k}"; done = f"{out}/test_preds.npy"
        if os.path.exists(done): preds.append(np.load(done)); print(f"model {k} already trained", flush=True); continue
        shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
        torch.manual_seed(100 * a.seed + k); np.random.seed(100 * a.seed + k)
        model = MPNNPOMModel(n_tasks=len(labels), batch_size=128, learning_rate=0.001, class_imbalance_ratio=ratios,
                             loss_aggr_type="sum", node_out_feats=100, edge_hidden_feats=75, edge_out_feats=100,
                             num_step_message_passing=5, mpnn_residual=True, message_aggregator_type="sum",
                             mode="classification", number_atom_features=GraphConvConstants.ATOM_FDIM,
                             number_bond_features=GraphConvConstants.BOND_FDIM, n_classes=1, readout_type="set2set",
                             num_step_set2set=3, num_layer_set2set=2, ffn_hidden_list=[392, 392], ffn_embeddings=256,
                             ffn_activation="relu", ffn_dropout_p=0.12, ffn_dropout_at_input_no_act=False,
                             weight_decay=1e-5, self_loop=False, optimizer_name="adam", log_frequency=32,
                             model_dir=out, device_name=a.device)
        best, best_test, t0 = -1, None, time.time()
        for ep in range(1, a.epochs + 1):
            model.fit(ds["train"], nb_epoch=1, max_checkpoints_to_keep=1, deterministic=False, restore=ep > 1)
            pv = model.predict(ds["val"]).reshape(len(parts["val"]), -1)
            v = macro(parts["val"][labels].values, pv)[0]
            if v > best: best, best_ep, best_test = v, ep, model.predict(ds["test"]).reshape(len(parts["test"]), -1)
            if ep == 1: print(f"model {k}: epoch 1 took {time.time() - t0:.0f}s", flush=True)
        np.save(done, best_test); preds.append(best_test)
        print(f"model {k} done: best val ROC {best:.4f} at epoch {best_ep}, {time.time() - t0:.0f}s", flush=True)
    P = np.mean(preds, 0)
    pd.concat([parts["test"][["smiles"]].reset_index(drop=True), pd.DataFrame(P, columns=labels)], axis=1).to_csv(
        f"results/openpom_{a.split}_s{a.seed}_preds.csv", index=False)
    roc, pr, n = macro(parts["test"][labels].values, P)
    out = {"model": "openpom", "split": a.split, "seed": a.seed, "macro_roc_auc": roc, "macro_pr_auc": pr, "labels_scored": n,
           "ensemble": len(preds), "epochs": a.epochs}
    json.dump(out, open(f"results/openpom_{a.split}_s{a.seed}.json", "w"), indent=2); print(json.dumps(out))

if __name__ == "__main__":
    main()
