import csv
import json

import pytest
from fastapi.testclient import TestClient

from api.app import app
from api.cli import main

client = TestClient(app)


@pytest.mark.parametrize("command", ["predict", "similar"])
def test_local_json_matches_api(command, capsysbinary):
    assert main([command, "CCCS", "-k", "3"]) == 0
    result = json.loads(capsysbinary.readouterr().out)
    if command == "predict":
        expected = client.post("/predict", json={"smiles": "CCCS", "top_k": 3})
    else:
        expected = client.get("/neighbours", params={"smiles": "CCCS", "k": 3})
    assert result == expected.json()


def test_local_batch(tmp_path):
    src, dest = tmp_path / "mols.csv", tmp_path / "out.csv"
    src.write_bytes(b"smiles\nCCCS\ninvalid\n")
    args = ["predict", str(src), "-o", str(dest), "--probabilities"]
    assert main(args) == 0
    expected = client.post("/predict_csv?probabilities=true", content=src.read_bytes())
    assert dest.read_bytes() == expected.content
    rows = list(csv.DictReader(dest.read_text().splitlines()))
    assert len(rows[0]) == 148 and rows[1]["error"] == "Invalid SMILES"
    assert main(args) == 1
    assert dest.read_bytes() == expected.content


@pytest.mark.parametrize("args", [["predict", "invalid"], ["similar", "CC", "-k", "51"],
                                  ["predict", "a.csv", "-k", "2"]])
def test_cli_input_errors(args):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
