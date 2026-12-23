from io import BytesIO
from urllib.error import HTTPError

import pytest
from fastapi.testclient import TestClient
from PIL import Image
import pypdfium2 as pdfium

from api.app import app
from api import demo_inputs

client = TestClient(app)


def test_name_cache_and_escaping(monkeypatch):
    calls = []

    def resolve(url, timeout):
        calls.append(url)
        return BytesIO(b'{"PropertyTable":{"Properties":[{"CID":702,"SMILES":"CCO","Title":"Ethanol"}]}}')

    monkeypatch.setattr(demo_inputs, "urlopen", resolve)
    demo_inputs.lookup.cache_clear()
    try:
        for query in ["  ETHANOL/TEST ", "ethanol/test"]:
            assert client.get("/resolve", params={"name": query}).json() == {
                "smiles": "CCO", "cid": 702, "title": "Ethanol"}
        assert len(calls) == 1 and "/ethanol%2Ftest/" in calls[0]
    finally:
        demo_inputs.lookup.cache_clear()


@pytest.mark.parametrize("code,expected", [(404, 404), (429, 503), (500, 503)])
def test_name_failure(monkeypatch, code, expected):
    def fail(url, timeout):
        raise HTTPError(url, code, "failed", {}, None)
    monkeypatch.setattr(demo_inputs, "urlopen", fail)
    assert client.get("/resolve?name=unknown").status_code == expected
    assert client.get("/resolve?name=%20").status_code == 422


@pytest.mark.parametrize("atoms,bonds,expected", [
    (["C","C","O"], [[0,1,1],[1,2,1]], "CCO"),
    (["C"]*6, [[i,(i+1)%6,1+i%2] for i in range(6)], "c1ccccc1"),
    (["C","N"], [[0,1,3]], "C#N"),
    (["C","O"], [[0,1,1],[1,0,2]], None),
    (["C","O"], [[0,1,3]], None),
    (["C","O"], [], None),
    (["C"], [[0,5,1]], None),
    ([], [], None),
])
def test_drawing(atoms, bonds, expected):
    r = client.post("/sketch", json={"atoms": atoms, "bonds": bonds})
    if expected:
        assert r.json() == {"smiles": expected}
    else:
        assert r.status_code == 422


def test_report_formats():
    r = client.get("/report/pdf?smiles=CCCS")
    assert r.headers["content-type"] == "application/pdf"
    assert "attachment" in r.headers["content-disposition"]
    with pdfium.PdfDocument(r.content) as doc:
        assert len(doc) == 1
        page = doc[0]
        textpage = page.get_textpage()
        text = textpage.get_text_bounded()
        assert "CCCS" in text and "Top 10 descriptors" in text and "Stereochemistry ignored" in text
        textpage.close()
        page.close()
    png = client.get("/report/png?smiles=CCCS")
    assert png.headers["content-type"] == "image/png"
    with Image.open(BytesIO(png.content)) as image:
        assert image.size == (1200, 1640)
        image.verify()
    assert client.get("/report/pdf?smiles=invalid").status_code == 422
    assert client.get("/report/xyz?smiles=CC").status_code == 422


def test_demo_assets():
    for asset in ("studio.css", "studio.js"):
        assert client.get("/static/" + asset).status_code == 200
