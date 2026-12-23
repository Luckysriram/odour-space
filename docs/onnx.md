# Smell predictor on ONNX Runtime

## Use the portable archive

Extract the entire archive. From its root, use a Python 3.11 virtual environment and run

```bash
python -m pip install -r requirements-onnx.txt
python predict_onnx.py "CCOC(=O)C" "CCCS" -k 5
```

Use `-k 138` for all descriptors. The command takes the largest fragment and removes stereochemistry, matching the API. It emits JSON on stdout. No server, GPU, PyTorch or Chemprop installation is needed. Inference is local. The model predicts labels for individual molecules and cannot distinguish enantiomers.

For pre-cleaned canonical SMILES, the Python interface returns probabilities in model label order.

```python
from api.onnx_predictor import OnnxPredictor

model = OnnxPredictor("dist/smell-blend.onnx")
p = model.predict_many(["CCO", "CCCS"])
print(dict(zip(model.labels, p[0].tolist())))
```

Use small batches (the command uses 16). Each molecule contributes a varying number of atoms and directed bonds. The model consumes float32 atom and bond features, a molecule membership matrix, RDKit descriptors, 23 shape descriptors, and int64 source, reverse and incoming bond indices. OpenPOM has its own atom ordering and features. The adapter constructs these tensors. RDKit conformer generation happens outside the graph and can dominate latency for a new molecule. The ONNX file alone does not parse SMILES.

The opset 18 graph contains all 20 networks, the shape imputation medians, learned transforms, weighted ensemble and final Platt calibration. It returns one float32 matrix of size batch by 138. Label and RDKit descriptor names are embedded in model metadata. Explicit incoming bond indices preserve repeated destinations under multithreaded inference. A zero padding row handles isolated atoms.

## Reproduce from the full source checkout

Starting with the project CPU environment (PyTorch 2.8.0 and Chemprop 2.3.1), run

```bash
python -m pip install -r requirements-onnx.txt onnx==1.17.0 protobuf==5.29.5
python src/export_onnx.py
python src/verify_onnx.py
python -m pytest -q
python src/package_onnx.py
```

The export uses the legacy TorchScript exporter for its explicit dynamic axes. The verifier runs the shipped PyTorch checkpoints and ONNX Runtime on all random_s0 test molecules in the saved prediction order. It rejects nonfinite values, output/label mismatch, absolute error of 0.001 or greater, or a drop in macro ROC-AUC or average precision at four decimal places. The report is in `results/phase8/onnx.json`. Its ONNX version field is the runtime version.

Size compares the 20 checkpoint files with the complete single-file graph. CheMeleon is loaded from half precision into float32 before export. Load times measure one construction after library imports. PyTorch includes the Chemprop catalog assets, while ONNX includes graph optimization. Warm timings are medians of five calls on the first one or 16 test molecules after warm-up, with two CPU threads, preprocessing and cached 3D shapes. They exclude interpreter startup and uncached conformer generation. Results depend on hardware and system load.

The portable archive includes the prediction runtime and verification report. Retraining, export, the web UI, search, neighbours and perception estimates require the full project.
