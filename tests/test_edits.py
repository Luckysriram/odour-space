import numpy as np
import pytest
from fastapi.testclient import TestClient
from rdkit import Chem

from api.app import app, predictor
from api.edits import enumerate_edits, directed_edits, directions, score_neighbourhood

client = TestClient(app)


def test_equivalent_sites_collapse():
    edits = enumerate_edits("c1ccccc1")
    assert {e.smiles for e in edits} == {"Cc1ccccc1", "Oc1ccccc1"}
    assert len(edits) == 2
    assert enumerate_edits("CCO") == enumerate_edits("OCC")


@pytest.mark.parametrize("source", ["CCO", "CC(=O)C", "COc1cc(C=O)ccc1O", "CC(=O)O", "CCS", "CC(C)CCC"])
def test_valid_local_edits(source):
    m = Chem.MolFromSmiles(source)
    edits = enumerate_edits(source)
    assert edits and len({e.smiles for e in edits}) == len(edits)
    for e in edits:
        candidate = Chem.MolFromSmiles(e.smiles)
        assert candidate and len(Chem.GetMolFrags(candidate)) == 1
        assert Chem.MolToSmiles(candidate) == e.smiles != Chem.MolToSmiles(m)
        assert abs(m.GetNumHeavyAtoms()-candidate.GetNumHeavyAtoms()) <= 1
        assert 0 <= e.site < candidate.GetNumAtoms()
        assert 0 <= e.similarity <= 1
        if e.change in ("Add methyl","Add hydroxyl","Methylate hydroxyl"):
            assert candidate.GetAtomWithIdx(e.site).GetDegree() == 1


def test_group_restrictions():
    assert "CC=O" in {e.smiles for e in enumerate_edits("CCO")}
    assert "CCO" in {e.smiles for e in enumerate_edits("CC=O")}
    assert not any("Carbonyl" in e.change for e in enumerate_edits("CC(=O)O"))
    assert not any(e.smiles == "CC(O)O" for e in enumerate_edits("CCO"))


@pytest.mark.parametrize("source", ["[CH3]", "[Na+]", "CC.C", "C"*41, "[CH3:3]CC"])
def test_unsupported_inputs(source):
    with pytest.raises(ValueError):
        enumerate_edits(source)


def test_multi_target_direction_cache_and_no_tradeoff():
    class Model:
        name = "fake"
        labels = ["green","fruity"]
        index = {}
        calls = 0

        def predict_many(self, batch):
            self.calls += 1
            # A bigger gain in fruity with worse green must be excluded.
            return np.array([[.5,.2],[.6,.99],[.4,.4],[.3,.5],[.2,.21],
                             [.5,.2],[.5,.2],[.5,.2]])
    model = Model()
    result = directed_edits(model,"CCO",["fruity","fruity"],["green"],2)
    assert result["matched"] == 3
    assert [r["score"] for r in result["candidates"]] == [.25,.155]
    assert result["candidates"][0]["delta"] == {"fruity":.3,"green":-.2}
    assert directed_edits(model,"CCO",["green"],[],1)["matched"] == 1
    assert model.calls == 1
    score_neighbourhood.cache_clear()


@pytest.mark.parametrize("more,less", [([],[]), (["green"],["green"]), (["bad"],[])])
def test_invalid_targets(more,less):
    with pytest.raises(ValueError):
        directions(["green"],more,less)


def test_directed_api():
    payload = {"smiles":"COc1cc(C=O)ccc1O","more":["fruity"],"less":["phenolic"],"k":2}
    r = client.post("/edits",json=payload)
    if not predictor.name.startswith("blend4"):
        assert r.status_code == 503
        return
    assert r.status_code == 200
    data = r.json()
    assert data["scored"] == 11 and len(data["candidates"]) == 2
    for item in data["candidates"]:
        p = predictor.predict(item["smiles"])
        assert item["delta"]["fruity"] > 0 > item["delta"]["phenolic"]
        for label in item["after"]:
            assert item["after"][label] == pytest.approx(float(p[predictor.labels.index(label)]), abs=1e-5)
        image = client.get("/depict", params={"smiles":item["smiles"],"site":item["site"]})
        assert image.status_code == 200 and "<ellipse" in image.text
    for changes in [{"more":["nonexistent"]},{"more":["phenolic"]},{"smiles":"invalid"},{"k":11}]:
        assert client.post("/edits",json={**payload,**changes}).status_code == 422
    assert client.get("/depict?smiles=CC&site=10").status_code == 422
