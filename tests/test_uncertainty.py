import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import app, confidence, predictor
from api.uncertainty import agreement, explain

client = TestClient(app)


@pytest.mark.parametrize("votes", range(5))
def test_first_choices(votes):
    parts = {str(i): [0.8, 0.3] if i < votes else [0.2, 0.6] for i in range(4)}
    support = agreement(["sweet", "green"], 0, parts)
    assert support["votes"] == votes
    assert support["label"] == "sweet"
    note = explain(False, 0.2, support, 0.8)
    assert "tentative" in note and "sweet" in note
    assert ("no majority" in note) == (votes <= 2)
    assert "below 50%" in explain(False, 0.7, support, 0.49)


def test_no_four_way_vote_for_fallback():
    assert agreement(["green"], 0, {"one": [0.5]}) is None
    assert "unavailable" in explain(False, 0.6, None, 0.6)


def test_training_neighbours_exclude_query():
    smi = confidence.train[0]
    result = confidence(smi, probability=0.7)
    assert result["in_training"] and result["nearest_train_smiles"] == smi
    assert "independent" in result["summary"]
    rows = result["neighbours"]
    assert len({r["smiles"] for r in rows}) == 3
    assert all(r["smiles"] != smi and r["smiles"] in confidence.train for r in rows)
    assert rows == sorted(rows, key=lambda r: -r["similarity"])


def test_unseen_and_similar_is_not_training_membership():
    # Reversing atom order gives an identical fingerprint, not a literal training key.
    from rdkit import Chem
    smi = confidence.train[0]
    mol = Chem.MolFromSmiles(smi)
    alternative = Chem.MolToSmiles(mol, rootedAtAtom=mol.GetNumAtoms() - 1, canonical=False)
    assert alternative != smi
    result = confidence(alternative, probability=0.5)
    assert not result["in_training"] and result["max_train_similarity"] == 1.0


@pytest.mark.skipif(not predictor.name.startswith("blend4"), reason="requires served blend")
def test_single_inference_and_unchanged_ranking(monkeypatch):
    smi = "COc1cc(C=O)ccc1O"
    raw = predictor.predict(smi)
    original = predictor.predict_parts
    calls = []

    def capture(batch):
        calls.append(original(batch))
        return calls[-1]

    monkeypatch.setattr(predictor, "predict_parts", capture)
    result = client.post("/predict", json={"smiles": smi, "top_k": 138}).json()
    assert len(calls) == 1
    assert result["labels"] == [{"label": predictor.labels[j], "probability": round(float(raw[j]), 4)}
                                for j in np.argsort(-raw)]
    support = result["confidence"]["agreement"]
    assert support["label"] == result["labels"][0]["label"]
    assert support["first_choices"] == {k: predictor.labels[v[0].argmax()] for k, v in calls[0].items()}
