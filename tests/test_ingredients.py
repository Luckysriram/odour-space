import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import app
from api.ingredients import ingredient_context

client = TestClient(app)


def test_public_snapshot():
    data = json.loads((Path(__file__).parents[1] / "api/ingredient_roles.json").read_text(encoding="utf8"))
    assert data["license"] == "https://creativecommons.org/licenses/by/4.0/"
    assert data["release"] == 257
    assert len({r["key"] for r in data["entries"]}) == len(data["entries"]) == 251
    assert all(r["roles"] and set(r["roles"]) <= data["roles"].keys() for r in data["entries"])


def test_both_roles():
    result = client.get("/ingredients", params={"smiles": "O=Cc1ccccc1"}).json()
    assert result["status"] == "matched"
    assert result["roles"] == ["flavouring", "fragrance"]
    assert result["record"]["id"] == "CHEBI:17169"


def test_original_structure_used_for_prediction_context():
    smiles = r"CC/C=C\CCO"
    result = client.post("/predict", json={"smiles": smiles}).json()
    assert result["ingredients"]["record"]["id"] == "CHEBI:28857"
    assert result["ingredients"]["roles"] == ["fragrance"]
    assert ingredient_context(result["smiles"])["status"] == "related"


@pytest.mark.parametrize("smiles,status", [
    ("CC/C=C/CCO", "related"), ("CCC=CCCO", "related"),
    ("COc1cc(C=O)ccc1O.[Na+]", "no_match"), ("C", "no_match"), ("*C", "unavailable"),
])
def test_no_role_inference(smiles, status):
    result = ingredient_context(smiles)
    assert result["status"] == status
    assert result["record"] is None and result["roles"] == []


def test_invalid_query():
    assert client.get("/ingredients", params={"smiles": "C("}).status_code == 422
