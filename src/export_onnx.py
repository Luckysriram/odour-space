"""Export the complete served blend as a dynamic, single-file ONNX graph."""
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from rdkit.Chem import Descriptors
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.onnx_predictor import features, OnnxPredictor
from api.chemprop_predictor import ChempropPredictor
from api.blend_predictor import BlendPredictor

MODELS = ROOT / "api/models"
OUTPUT = ROOT / "dist/smell-blend.onnx"


def load_blend():
    model = BlendPredictor(ChempropPredictor(MODELS / "chemprop", ROOT / "api/chemprop_assets.npz"), MODELS)
    if len(model.parts) != 4 or any(len(p.models) != 5 for p in model.parts.values()):
        raise ValueError("Expected all 20 ensemble members")
    return model


def aggregate(rows, neighbours):
    """Gather explicitly to avoid concurrent updates to repeated scatter destinations."""
    padded = torch.cat([rows, rows.new_zeros(1, rows.size(1))], 0)
    return padded[neighbours].sum(1)


def chemprop(m, atoms, bonds, sources, neighbours, reverse, membership, desc):
    mp = m.message_passing
    src = sources
    initial = mp.W_i(torch.cat([atoms[src], bonds], 1))
    h = mp.tau(initial)
    for _ in range(1, mp.depth):
        if mp.undirected:
            h = (h + h[reverse]) / 2
        messages = aggregate(h, neighbours)[src] - h[reverse]
        h = mp.update(messages, initial)
    node = mp.finalize(aggregate(h, neighbours), atoms, None)
    total = membership @ node
    if type(m.agg).__name__ == "MeanAggregation":
        total = total / membership.sum(1, keepdim=True)
    elif type(m.agg).__name__ == "NormAggregation":
        total = total / m.agg.norm
    else:
        raise ValueError("Unsupported pooling")
    fp = m.bn(total)
    if desc is not None:
        fp = torch.cat([fp, m.X_d_transform(desc)], 1)
    return m.predictor(fp)


def openpom(m, atoms, sources, neighbours, bonds, membership):
    src = sources
    conv = m.mpnn.gnn_layer
    kernel = conv.edge_func(bonds).reshape(-1, conv.d, conv.d)
    h = m.mpnn.project_node_feats(atoms)
    for _ in range(m.mpnn.steps):
        msg = (h[src].unsqueeze(-1) * kernel).sum(1)
        update = torch.relu(aggregate(msg, neighbours) + h + conv.bias)
        out, _ = m.mpnn.gru(update.unsqueeze(0), h.unsqueeze(0))
        h = out.squeeze(0)
    msg = torch.cat([h[src], m.project_edge_feats(bonds)], 1)
    node = aggregate(msg, neighbours)
    # Masked attention keeps each molecule independent during Set2Set pooling.
    readout = m.readout_set2set
    z = node.new_zeros(readout.n_layers, membership.size(0), readout.input_dim)
    state = (z, z)
    qstar = node.new_zeros(membership.size(0), 2 * readout.input_dim)
    for _ in range(readout.n_iters):
        q, state = readout.lstm(qstar.unsqueeze(0), state)
        query = q.squeeze(0)
        scores = (query @ node.T).masked_fill(membership == 0, -torch.inf)
        qstar = torch.cat([query, scores.softmax(1) @ node], 1)
    return m.ffn(qstar)[1].sigmoid()


class ExportBlend(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.parts = nn.ModuleDict({k: nn.ModuleList(v.models) for k, v in model.parts.items()})
        self.weights = model.weights
        self.a, self.b = model.calib
        self.register_buffer("median", torch.from_numpy(model.parts["shape"].median))

    def forward(self, atoms, bonds, sources, neighbours, reverse, membership, descriptors, shapes, pom_atoms, pom_sources, pom_neighbours, pom_bonds):
        shape = torch.where(shapes.isnan(), self.median, shapes)
        inputs = {"chemprop": descriptors, "shape": torch.cat([shape, descriptors], 1), "chemeleon": None}
        parts = []
        for name, models in self.parts.items():
            if name == "openpom":
                values = [openpom(m, pom_atoms, pom_sources, pom_neighbours, pom_bonds, membership) for m in models]
            else:
                values = [chemprop(m, atoms, bonds, sources, neighbours, reverse, membership, inputs[name]) for m in models]
            parts.append(torch.stack(values).mean(0) * self.weights[name])
        p = sum(parts).clamp(1e-7, 1-1e-7)
        return (self.a * torch.log(p / (1-p)) + self.b).sigmoid()


@torch.no_grad()
def export(model, path):
    batch = features(["CCCS", "c1ccccc1"])
    axes = {k: {0: "atoms_count"} for k in ("atoms", "pom_atoms")}
    axes.update({k: {0: "directed_bonds"} for k in ("bonds", "pom_bonds", "reverse", "sources", "pom_sources")})
    axes.update({k: {0: "atoms_count", 1: "degree"} for k in ("neighbours", "pom_neighbours")})
    axes.update({k: {0: "batch"} for k in ("descriptors", "shapes", "probabilities")})
    axes["membership"] = {0: "batch", 1: "atoms_count"}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(ExportBlend(model).eval(), tuple(map(torch.from_numpy, batch.values())), str(path),
                      input_names=list(batch), output_names=["probabilities"], dynamic_axes=axes,
                      opset_version=18, dynamo=False)
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {"labels": json.dumps(model.labels),
        "descriptors": json.dumps([name for name, _ in Descriptors.descList]), "model": model.name})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


if __name__ == "__main__":
    model = load_blend()
    export(model, OUTPUT)
    runtime = OnnxPredictor(OUTPUT)
    for sample in [["CCCS"], ["C", "CCO", "CC(=O)O"], ["C"]]:
        error = np.max(np.abs(runtime.predict_many(sample) - model.predict_many(sample)))
        print(sample, error)
        if not error < 1e-3:
            raise ValueError("ONNX smoke test failed")
