"""Step 32 release check. Run after export, from the repository root."""
from hashlib import sha256
import json
from time import perf_counter
from statistics import median

import numpy as np
import onnxruntime as ort
import pandas as pd
import rdkit
import torch

from export_onnx import ROOT, MODELS, OUTPUT, OnnxPredictor, load_blend
from score_preds import macro


def timed(fn):
    start = perf_counter()
    result = fn()
    return result, perf_counter() - start


def check(reference, actual):
    if (reference.shape != actual.shape or not np.isfinite(reference).all()
            or not np.all((actual >= 0) & (actual <= 1))):
        raise ValueError("Invalid model outputs")
    error = float(np.max(np.abs(reference - actual)))
    if error >= 1e-3:
        raise ValueError(f"ONNX parity failed: max absolute error {error}")
    return error


def run():
    torch.set_num_threads(2)
    pt, pt_load = timed(load_blend)
    runtime, ort_load = timed(lambda: OnnxPredictor(OUTPUT, threads=2))
    if pt.labels != runtime.labels or len(pt.labels) != 138:
        raise ValueError("Label order differs")
    smiles = pd.read_csv(ROOT / "results/chemeleon_r2_random_s0_preds.csv").smiles.tolist()
    train = json.loads((ROOT / "api/confidence.json").read_text())["train_smiles"]
    if len(smiles) != 492 or len(set(smiles)) != 492 or set(smiles).intersection(train):
        raise ValueError("Expected 492 distinct random_s0 test molecules")
    indices = [pt.index[s] for s in smiles]
    if np.load(ROOT / "api/search_assets.npz")["train"][indices].any():
        raise ValueError("Training molecule in test set")
    predictions = {"pytorch": [], "onnx": []}
    for i in range(0, len(smiles), 16):
        batch = smiles[i:i+16]
        reference = pt.predict_many(batch)
        actual = runtime.predict_many(batch)
        error = check(reference, actual)
        print(i, error, flush=True)
        predictions["pytorch"].append(reference)
        predictions["onnx"].append(actual)
    p, q = [np.vstack(rows) for rows in predictions.values()]
    y = pt.true[indices].astype(int)
    report = dict(split="random_s0", molecules=len(y), labels=len(pt.labels),
                  max_abs_error=check(p, q), mean_abs_error=float(np.mean(abs(p-q))),
                  tolerance=0.001, threads=2, batch_size=16, provider="CPUExecutionProvider",
                  sha256=sha256(OUTPUT.read_bytes()).hexdigest(), rdkit=rdkit.__version__,
                  pytorch=dict(version=torch.__version__, load_s=pt_load,
                               bytes=sum(f.stat().st_size for f in MODELS.rglob("*.pt"))),
                  onnx=dict(version=ort.__version__, load_s=ort_load, bytes=OUTPUT.stat().st_size))
    for name, model, pred in [("pytorch", pt, p), ("onnx", runtime, q)]:
        roc, ap, n = macro(y, pred)
        row = report[name]
        row.update(roc_auc=roc, average_precision=ap, labels_scored=n)
        for size in [1, 16]:
            batch = smiles[:size]
            model.predict_many(batch)
            row[f"warm_{size}_ms"] = 1000 * median(timed(lambda: model.predict_many(batch))[1] for _ in range(5))
    for metric in ["roc_auc", "average_precision"]:
        if round(report["onnx"][metric], 4) < round(report["pytorch"][metric], 4):
            raise ValueError(f"{metric} regressed")
    text = json.dumps(report, indent=2)
    print(text)
    (ROOT / "results/phase8/onnx.json").write_text(text + "\n")


if __name__ == "__main__":
    run()
