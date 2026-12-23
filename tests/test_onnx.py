"""The integration checks run when the optional ONNX artifact is present."""
from pathlib import Path

import numpy as np
import pytest

from api.onnx_predictor import features, incoming, OnnxPredictor
from predict_onnx import canonical


def test_repeated_destinations_and_isolated_atom():
    assert incoming([0, 1, 0], 3).tolist() == [[0, 2], [1, 3], [3, 3]]
    assert incoming([], 2).tolist() == [[0], [0]]


def test_graph_layout():
    batch = features(["CCO", "C"])
    assert batch["membership"].tolist() == [[1, 1, 1, 0], [0, 0, 0, 1]]
    assert batch["reverse"].tolist() == [1, 0, 3, 2]
    assert batch["atoms"].shape == (4, 72)
    assert batch["bonds"].shape == (4, 14)
    with pytest.raises(ValueError):
        features([])


def test_onnx_canonicalization():
    assert canonical("CCO.[Na+]") == "CCO"
    assert canonical("C[C@H](O)Cl") == canonical("C[C@@H](O)Cl")
    with pytest.raises(ValueError):
        canonical("invalid")


def test_exported_blend():
    path = Path("dist/smell-blend.onnx")
    if not path.exists():
        pytest.skip("Run python src/export_onnx.py to enable parity test")
    pytest.importorskip("onnxruntime")
    from api.app import predictor
    if not predictor.name.startswith("blend4"):
        pytest.skip("Requires the four-ensemble reference")
    model = OnnxPredictor(path, threads=4)
    assert model.labels == predictor.labels
    for batch in [["C"], ["CCCN(CCC)CCC", "CCC(C)C1CCCCC1=O", "CCO", "c1ccccc1", "C"]]:
        reference = predictor.predict_many(batch)
        for _ in range(2):
            actual = model.predict_many(batch)
            assert actual.shape == (len(batch), 138)
            assert np.max(np.abs(reference - actual)) < 1e-3
