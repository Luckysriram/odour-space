from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phase8 import OUT, assign_folds, calibration, catalog, choose_weights, partitions
from phase8_panel import bootstrap
from phase8_reserve import reserve


def test_frozen_scaffold_benchmark():
    df = catalog()
    manifest = pd.read_csv(OUT / "folds.csv").set_index("smiles")
    assert manifest.index.equals(df.index)
    folds = manifest.test_fold.to_numpy()
    np.testing.assert_array_equal(assign_folds(df.index), folds)
    scaffolds = np.array([MurckoScaffoldSmiles(smiles=s) for s in df.index])
    seen = np.zeros(len(df), int)
    for i in range(5):
        tr, va, te = partitions(folds, i)
        assert tr.any() and va.any() and te.any()
        np.testing.assert_array_equal(tr.astype(int) + va + te, np.ones(len(df)))
        groups = [set(scaffolds[x]) for x in (tr, va, te)]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        assert "" in groups[0]
        seen += te
    np.testing.assert_array_equal(seen, scaffolds != "")


def test_reject_duplicate_molecules():
    with pytest.raises(ValueError):
        assign_folds(["CC", "CC"])


def test_local_blend():
    y = np.array([[0], [1], [0], [1]])
    w = choose_weights(y, [1-y, y])
    assert w[1] > w[0] and np.isclose(w.sum(), 1)
    with pytest.raises(ValueError):
        choose_weights(y, [np.full(y.shape, np.nan), y])


def test_calibration_excludes_unknowns_and_handles_one():
    y = np.array([[1, 0], [0, 1], [0, 0]])
    p = np.array([[1., 0.], [0.2, 1.], [0.99, 0.]])
    mask = np.array([[True, False], [True, False], [False, False]])
    r = calibration(y, p, ["a", "b"], mask)
    assert r.n.tolist() == [2, 0]
    assert r.ece[0] == pytest.approx(.1)
    assert r.brier[0] == pytest.approx(.02)
    assert np.isnan(r.ece[1])


def test_paired_molecule_bootstrap():
    x = np.arange(40).reshape(20, 2)
    r = bootstrap(x, x * [1, -1], repeats=50)
    np.testing.assert_allclose(r.rho, [1, -1, 0], atol=1e-12)
    assert r.loc["macro", "high"] == pytest.approx(0)


def test_reserve_canonicalizes_and_excludes_overlap():
    df = pd.DataFrame({"CanonicalSMILES": ["OCC", "CCO", "CN", "NC", "CCO.Cl"]})
    assert reserve(df, {"CCO"}) == ["CN"]
