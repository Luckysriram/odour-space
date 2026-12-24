from concurrent.futures import ThreadPoolExecutor
import json
import sys

import pytest
from fastapi.testclient import TestClient

from api import feedback
from api.app import app, predictor

client = TestClient(app)
flag = dict(smiles="CCO", model=predictor.name, label="sweet", issue="too_high")


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch):
    path = tmp_path / "private/feedback.sqlite3"
    monkeypatch.setenv("FEEDBACK_DB", str(path))
    return path


def rows():
    with feedback.queue() as db:
        return [dict(row) for row in db.execute("SELECT * FROM flags ORDER BY id")]


def test_private_review_queue(monkeypatch, capsys):
    def no_inference(*args):
        pytest.fail("A flag must not require inference")

    monkeypatch.setattr(predictor, "predict", no_inference)
    result = client.post("/feedback", json=flag)
    assert result.status_code == 202 and result.json() == {"status": "accepted"}
    assert client.get("/feedback").status_code == 405
    assert client.post("/feedback/review", json={}).status_code == 404
    monkeypatch.setattr(sys, "argv", ["feedback", "list"])
    feedback.main()
    row = json.loads(capsys.readouterr().out)
    assert row["status"] == "pending" and row["model"] == predictor.name
    assert row["structure"] == row["model_smiles"] == "CCO"
    assert row["issue"] == "too_high" and row["label"] == "sweet"
    with pytest.raises(ValueError):
        feedback.review(row["id"], "verified", " ")
    monkeypatch.setattr(sys, "argv", ["feedback", "review", str(row["id"]), "dismissed",
                                      "--evidence", "No supporting measurements"])
    feedback.main()
    with pytest.raises(ValueError):
        feedback.review(row["id"], "verified", "different decision")
    assert client.post("/feedback", json={**flag, "smiles": "OCC"}).status_code == 202
    saved, = rows()
    assert saved["status"] == "dismissed" and saved["reviewed_utc"]
    assert saved["evidence"] == "No supporting measurements"


@pytest.mark.parametrize("change,code", [
    ({"model": "obsolete"}, 409), ({"smiles": "C("}, 422), ({"smiles": "C"*101}, 422),
    ({"label": "unlisted"}, 422), ({"issue": "other"}, 422),
    ({"status": "verified"}, 422), ({"comment": "private text"}, 422),
])
def test_invalid_flag_does_not_create_storage(database, change, code):
    assert client.post("/feedback", json={**flag, **change}).status_code == code
    assert not database.exists()


def test_distinct_reports_and_review():
    for smiles in [r"CC/C=C\CCO", "CC/C=C/CCO"]:
        for issue in ["too_low", "too_high"]:
            assert client.post("/feedback", json={**flag, "smiles": smiles, "issue": issue}).status_code == 202
    saved = rows()
    assert len(saved) == 4
    assert len({row["structure"] for row in saved}) == 2
    assert len({row["model_smiles"] for row in saved}) == 1
    feedback.review(saved[0]["id"], "verified", "Example panel record")
    assert rows()[0]["status"] == "verified"


def test_concurrent_retries():
    def send(_):
        return client.post("/feedback", json=flag).status_code

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(send, range(8))) == [202] * 8
    assert len(rows()) == 1


def test_capacity_rolls_back_new_flags_but_accepts_retries(monkeypatch):
    monkeypatch.setattr(feedback, "MAX_FLAGS", 1)
    assert client.post("/feedback", json=flag).status_code == 202
    assert client.post("/feedback", json=flag).status_code == 202
    assert client.post("/feedback", json={**flag, "issue": "too_low"}).status_code == 503
    assert len(rows()) == 1


def test_unwritable_storage(database):
    database.mkdir(parents=True)
    response = client.post("/feedback", json=flag)
    assert response.status_code == 503 and str(database) not in response.text
