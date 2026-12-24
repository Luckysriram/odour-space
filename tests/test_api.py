from fastapi.testclient import TestClient
from api.app import app, predictor

client = TestClient(app)
CHEMPROP = predictor.name.startswith(("chemprop", "blend4"))  # any served neural model (logreg is the fallback)

def top(smiles, k=5):
    return [x["label"] for x in client.post("/predict", json={"smiles": smiles, "top_k": k}).json()["labels"]]

def test_health():
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["labels"] == 138 and r["version"] and r["model"] == predictor.name

def test_invalid_smiles_is_422():
    assert client.post("/predict", json={"smiles": "not-a-molecule"}).status_code == 422
    assert client.get("/neighbours", params={"smiles": ""}).status_code == 422

def test_onion_thiol_smells_sulfurous():
    assert {"sulfurous", "onion", "garlic", "alliaceous"} & set(top("CCCS"))  # propanethiol

def test_ester_smells_fruity():
    assert "fruity" in top("CCCC(=O)OCC")  # ethyl butyrate

def test_musk_smells_musky():
    assert "musk" in top("CC1CCCCCCCCCCCCC(=O)C1", 3)  # muscone

def test_neighbours_shape():
    r = client.get("/neighbours", params={"smiles": "COc1cc(C=O)ccc1O", "k": 3}).json()
    assert len(r["neighbours"]) == 3 and all(n["smiles"] != r["smiles"] for n in r["neighbours"])

def test_salt_is_stripped_like_training():
    r = client.post("/predict", json={"smiles": "CCCC(=O)[O-].[Na+]"}).json()
    assert r["smiles"] == "CCCC(=O)[O-]"

def test_enantiomers_get_identical_predictions():  # documented stereo blind spot
    a = client.post("/predict", json={"smiles": "CC1=CC[C@@H](CC1=O)C(C)=C", "top_k": 138}).json()
    b = client.post("/predict", json={"smiles": "CC1=CC[C@H](CC1=O)C(C)=C", "top_k": 138}).json()
    # The reference lookup preserves chirality even when the model ignores it.
    assert a["ingredients"].pop("inchikey") != b["ingredients"].pop("inchikey")
    assert a == b and a["in_dataset"] and "@" not in a["smiles"]

def test_known_molecule_reports_labels():
    r = client.post("/predict", json={"smiles": "COc1cc(C=O)ccc1O"}).json()  # vanillin
    assert r["in_dataset"] and "vanilla" in r["known_labels"]

def test_depict_svg():
    r = client.get("/depict", params={"smiles": "CCO", "dark": True})
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml") and "<svg" in r.text

def test_demo_page():
    r = client.get("/")
    assert r.status_code == 200 and "Smell predictor" in r.text

def test_map_matches_model():
    r = client.get("/map")
    if not CHEMPROP:
        assert r.status_code == 404; return
    m = r.json()
    assert len(m["points"]) == len(m["smiles"]) == 4919 and len(m["labels"]) == 138

def test_neighbour_positions_for_new_molecule():
    if not CHEMPROP: return
    r = client.get("/neighbours", params={"smiles": "CCCCCCCCCCCCCCCCCCCCO", "k": 4}).json()  # not in the data
    assert r["xy"] is not None and r["xy_is_estimate"]

def test_families():
    r = client.post("/predict", json={"smiles": "CCCC(=O)OCC"}).json()  # ethyl butyrate
    fams = r["families"]
    assert len(fams) == 20 and fams[0]["family"] == "fruity"
    assert all(a["probability"] >= b["probability"] for a, b in zip(fams, fams[1:]))

def test_confidence_and_likely_labels():
    from api.app import confidence
    if confidence is None: return
    near = client.post("/predict", json={"smiles": "COc1cc(C=O)ccc1O"}).json()  # vanillin
    far = client.post("/predict", json={"smiles": "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)N1CCOCC1"}).json()
    assert near["confidence"]["level"] != "unlike the training data"
    assert far["confidence"]["level"] == "unlike the training data" and far["confidence"]["max_train_similarity"] < 0.5
    if CHEMPROP:
        assert "vanilla" in near["likely_labels"]
        p = {l["label"]: l["probability"] for l in near["labels"]}
        assert all(p[l] >= confidence.threshold for l in near["likely_labels"] if l in p)

def test_extreme_descriptors_are_clipped():  # perfluorinated: descriptors >100 SD out; unclipped it was "floral 100%, soapy 100%"
    if not CHEMPROP: return
    r = client.post("/predict", json={"smiles": "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)N1CCOCC1", "top_k": 3}).json()
    assert r["labels"][0]["probability"] < 0.95 and "floral" != r["labels"][0]["label"]

def test_explain_points_at_sulfur():
    r = client.get("/explain", params={"smiles": "CCCS", "label": "sulfurous"})
    if not CHEMPROP:
        assert r.status_code == 404; return
    atoms = r.json()["atoms"]
    assert max(atoms, key=lambda a: a["score"])["symbol"] == "S" and "<svg" in r.json()["svg"]
    assert client.get("/explain", params={"smiles": "CCCS", "label": "not-a-label"}).status_code == 422

def test_search_by_smell():
    r = client.get("/search", params={"include": "woody,amber", "exclude": "smoky", "k": 5})
    from api.app import smell_index
    if smell_index is None:
        assert r.status_code == 404; return
    r = r.json()
    assert r["recorded_matches"] > 0 and len(r["results"]) == 5
    for x in r["results"]:
        assert x["recorded_match"] and {"woody", "amber"} <= set(x["labels"]) and "smoky" not in x["labels"]
    assert client.get("/search", params={"include": "woodyy"}).status_code == 422
    assert client.get("/search", params={"include": " "}).status_code == 422

def test_substitutes_are_structurally_different_musks():
    from api.app import smell_index
    if smell_index is None: return
    r = client.get("/substitutes", params={"smiles": "CC1CCCCCCCCCCCCC(=O)C1", "k": 5}).json()  # muscone
    subs = r["substitutes"]
    assert len(subs) == 5 and all(x["structure_similarity"] < 0.4 for x in subs)
    assert sum("musk" in x["labels"] for x in subs) >= 4

def test_predict_csv():
    import csv, io
    body = "name,smiles\nvanillin,COc1cc(C=O)ccc1O\nbad,not-a-molecule\nsalt,CCCC(=O)[O-].[Na+]\n"
    r = client.post("/predict_csv", content=body, headers={"Content-Type": "text/csv"}, params={"probabilities": True})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert [x["input"] for x in rows] == ["COc1cc(C=O)ccc1O", "not-a-molecule", "CCCC(=O)[O-].[Na+]"]
    assert rows[0]["in_dataset"] == "True" and "vanilla" in rows[0]["known_labels"] and float(rows[0]["vanilla"]) > 0.5
    assert rows[1]["error"] == "Invalid SMILES" and rows[1]["smiles"] == ""
    assert rows[2]["smiles"] == "CCCC(=O)[O-]"
    headerless = client.post("/predict_csv", content="CCO\nCCCS\n", headers={"Content-Type": "text/csv"})
    assert len(list(csv.DictReader(io.StringIO(headerless.text)))) == 2
    assert client.post("/predict_csv", content="", headers={"Content-Type": "text/csv"}).status_code == 422

def test_perception_estimates():
    from api.app import perception
    if perception is None: return
    thiol = client.post("/predict", json={"smiles": "CCCS"}).json()["perception"]
    vanillin = client.post("/predict", json={"smiles": "COc1cc(C=O)ccc1O"}).json()["perception"]
    for q in (thiol, vanillin):
        assert 0 <= q["intensity"]["value"] <= 100 and 0 <= q["pleasantness"]["value"] <= 100 and q["intensity"]["cv_r"] > 0.5
    assert vanillin["pleasantness"]["value"] > thiol["pleasantness"]["value"] + 20

def test_blend_is_weighted_parts():
    if not predictor.name.startswith("blend4"): return
    import numpy as np
    smi = ["CCOC(=O)C", "CCCS", "COc1cc(C=O)ccc1O"]
    parts = predictor.predict_parts(smi)
    assert set(parts) == {"chemprop", "shape", "chemeleon", "openpom"}
    raw = sum(predictor.weights[k] * v for k, v in parts.items())
    blend = predictor.predict_many(smi)
    # Platt is increasing, so per molecule the label order of the blend equals that of the weighted sum
    for r, b in zip(raw, blend):
        assert (np.argsort(r) == np.argsort(b)).mean() > 0.95
