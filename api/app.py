"""Smell predictor API + demo page.  Run: uvicorn api.app:app --reload  ->  http://127.0.0.1:8000 (demo), /docs (API)
Model: the 50/50 average of the tuned Chemprop ensemble (api/models/chemprop + api/chemprop_assets.npz, built by
api/build_chemprop_assets.py) and an OpenPOM ensemble (api/models/openpom, api/build_openpom_models.py); see
api/combined_predictor.py. MODEL_KIND=chemprop serves Chemprop alone.
Falls back to the logistic-regression baseline (api/model.joblib, api/train_and_save.py) when Chemprop or its files
are missing, or when MODEL_KIND=logreg. Endpoints and response shapes are the same for both."""
import os, sys
from pathlib import Path
from typing import Literal
from fastapi.staticfiles import StaticFiles
from api.demo_inputs import lookup, Sketch
from api.edits import EditRequest, directed_edits
from api.ingredients import ingredient_context
from api import feedback
import sqlite3
from api.uncertainty import agreement, explain as explain_uncertainty
import joblib, numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.MolStandardize import rdMolStandardize
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src")); sys.path.insert(0, str(HERE.parent))
from baseline import featurize
RDLogger.DisableLog("rdApp.*")
VERSION = "0.10.0"

class LogregPredictor:
    """Baseline: logistic regression on Morgan counts; neighbours by cosine similarity of predicted label profiles."""
    def __init__(self, path):
        b = joblib.load(path)
        self.name, self.model, self.labels = b["name"], b["model"], b["labels"]
        self.smiles, self.true, self.space = b["smiles"], b["true"].astype(bool), b["space"]
        self.unit = self.space / np.linalg.norm(self.space, axis=1, keepdims=True)
        self.index = {s: i for i, s in enumerate(self.smiles)}
        self.metrics, self.xy = "random split, 3 seeds: ROC-AUC 0.853 (baseline)", None
    def predict(self, smiles):
        return self.model.predict_proba(featurize([smiles]))[0]
    def neighbours(self, smiles, k):
        q = self.predict(smiles); q = q / np.linalg.norm(q); sim = self.unit @ q
        order = [i for i in np.argsort(-sim) if self.smiles[i] != smiles][:k]
        return [(self.smiles[i], float(sim[i]), [l for l, y in zip(self.labels, self.true[i]) if y], None) for i in order]
    def place(self, smiles, k=10):
        return None, smiles in self.index

def load_predictor():
    """MODEL_KIND: auto (default: the four-model blend if its files are present, else the Chemprop + OpenPOM average,
    else Chemprop, else logreg), blend, combined, chemprop or logreg."""
    kind = os.environ.get("MODEL_KIND", "auto")
    cdir, assets, pdir = HERE / "models/chemprop", HERE / "chemprop_assets.npz", HERE / "models/openpom"
    if kind in ("auto", "blend", "combined", "chemprop"):
        try:
            from api.chemprop_predictor import ChempropPredictor
            cp = ChempropPredictor(cdir, assets)
        except (ImportError, FileNotFoundError) as e:
            if kind != "auto": raise
            print(f"Chemprop model unavailable ({e}); falling back to logistic regression", file=sys.stderr)
            return LogregPredictor(os.environ.get("MODEL_PATH", str(HERE / "model.joblib")))
        if kind == "chemprop": return cp
        if kind in ("auto", "blend"):
            try:
                from api.blend_predictor import BlendPredictor
                return BlendPredictor(cp, HERE / "models")
            except (ImportError, FileNotFoundError) as e:
                if kind == "blend": raise
                print(f"Blend models unavailable ({e}); trying the Chemprop + OpenPOM average", file=sys.stderr)
        try:
            import json
            from api.combined_predictor import CombinedPredictor
            meta = json.load(open(pdir / "meta.json")) if (pdir / "meta.json").exists() else {}
            return CombinedPredictor(cp, pdir, metrics=meta.get("metrics"))
        except (ImportError, FileNotFoundError) as e:
            if kind == "combined": raise
            print(f"OpenPOM models unavailable ({e}); serving Chemprop alone", file=sys.stderr)
            return cp
    return LogregPredictor(os.environ.get("MODEL_PATH", str(HERE / "model.joblib")))

predictor = load_predictor()

def load_families(labels):
    """Odour families from data/label_taxonomy.csv ('general' words such as fresh or bitter belong to none).
    A family's probability is the max over its member labels: on the test sets this ranks as well as a model
    trained on family targets directly (results/label_cleanup.md)."""
    import csv
    fam = {r["label"]: r["family"] for r in csv.DictReader(open(HERE.parent / "data/label_taxonomy.csv"))}
    groups = {}
    for j, l in enumerate(labels):
        if fam[l] != "general": groups.setdefault(fam[l].replace("_", " / "), []).append(j)
    return groups

FAMILIES = load_families(predictor.labels)

class Confidence:
    """Similarity to the served model's training set and what it means for trust (phase 6, step 20).
    In testing, confident predictions (>= 0.5) for molecules unlike the training data were right about half the time,
    while the model claimed about two-thirds; close to the training data they were right as often as claimed.
    The novelty statistics and yes/no threshold describe the served four-ensemble blend."""
    def __init__(self, path):
        from rdkit.Chem import rdFingerprintGenerator
        import json
        c = json.load(open(path))
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.train = c["train_smiles"]; self.fps = [self.gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in self.train]
        self.threshold, self.bins = c["threshold"], c["novelty"]
        self.train_index = {s: i for i, s in enumerate(self.train)}
    def __call__(self, smiles, *, probability=None, support=None):
        from rdkit import DataStructs
        sims = DataStructs.BulkTanimotoSimilarity(self.gen.GetFingerprint(Chem.MolFromSmiles(smiles)), self.fps)
        seen = smiles in self.train_index
        i = self.train_index[smiles] if seen else int(np.argmax(sims))
        s = float(sims[i])
        b = next(b for b in self.bins if b["tanimoto_from"] <= s < b["tanimoto_to"] or (s >= 1 and b["tanimoto_to"] >= 1))
        result = {"max_train_similarity": round(s, 3), "nearest_train_smiles": self.train[i], "level": b["level"],
                  "note": f"In blend tests for this similarity range (Tanimoto {b['tanimoto_from']:.1f}–{b['tanimoto_to']:.1f}), "
                          f"predictions of 50% or more averaged {b['mean_predicted']:.0%} and matched recorded labels {b['observed']:.0%} of the time."}
        if probability is not None:
            order = np.argsort(-np.asarray(sims), kind="stable")
            others = [j for j in order[:4] if self.train[j] != smiles][:3]
            result.update(in_training=seen, agreement=support,
                          summary=explain_uncertainty(seen, s, support, probability),
                          neighbours=[{"smiles": self.train[j], "similarity": round(sims[j], 3)}
                                      for j in others])
        return result

SEARCH_PATH = HERE / "search_assets.npz"
if SEARCH_PATH.exists() and (HERE / "chemprop_assets.npz").exists():
    from api.search import SmellIndex
    smell_index = SmellIndex(HERE / "chemprop_assets.npz", SEARCH_PATH)
else:
    smell_index = None

def label_list(text, name):
    out = [l.strip() for l in (text or "").split(",") if l.strip()]
    bad = [l for l in out if l not in predictor.labels]
    if bad: raise HTTPException(status_code=422, detail=f"unknown {name} label(s): {', '.join(bad)}")
    return out

PERC_PATH = HERE / "perception.joblib"
if PERC_PATH.exists():
    from api.perception import Perception
    perception = Perception(PERC_PATH)
else:
    perception = None

CONF_PATH = HERE / "confidence.json"
confidence = Confidence(CONF_PATH) if CONF_PATH.exists() else None
app = FastAPI(title="Smell predictor", version=VERSION)

app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/resolve")
def resolve(name: str = Query(min_length=1, max_length=160)):
    key = " ".join(name.split()).lower()
    if not key or key in (".", ".."):
        raise HTTPException(422, "Enter a molecule name.")
    result = lookup(key)
    canonical(result["smiles"])
    return result


@app.post("/sketch")
def sketch(body: Sketch):
    return {"smiles": canonical(body.to_smiles())}


@app.get("/report/{fmt}")
def report(fmt: Literal["pdf", "png"], smiles: str):
    from api.report import render_report
    result = predict(PredictIn(smiles=smiles, top_k=10))
    return Response(render_report(result, fmt), media_type="application/pdf" if fmt == "pdf" else "image/png",
                    headers={"Content-Disposition": f'attachment; filename="odour-profile.{fmt}"'})


class PredictIn(BaseModel):
    smiles: str = Field(..., examples=["COc1cc(C=O)ccc1O"])
    top_k: int = Field(8, ge=1, le=138)

def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles and len(smiles) < 500 else None
    if mol is None or mol.GetNumAtoms() == 0:
        raise HTTPException(status_code=422, detail="Invalid SMILES")
    mol = rdMolStandardize.LargestFragmentChooser().choose(mol)  # same cleaning as src/splits.py; stereo is dropped below
    if mol.GetNumHeavyAtoms() > 100:
        raise HTTPException(status_code=422, detail="Molecule too large (max 100 heavy atoms)")
    return Chem.MolToSmiles(mol, isomericSmiles=False)

@app.get("/health")
def health():
    return {"status": "ok", "version": VERSION, "model": predictor.name, "labels": len(predictor.labels),
            "metrics": predictor.metrics, "map": predictor.xy is not None,
            "likely_threshold": confidence.threshold if confidence else None,
            "edits": predictor.name.startswith("blend4"),
            "search": smell_index is not None, "label_names": predictor.labels}


@app.post("/edits")
def edit_search(body: EditRequest):
    """Rank single edits improving every target by at least 0.1 percentage point."""
    if not predictor.name.startswith("blend4"):
        raise HTTPException(503, "Directed edits require the four-ensemble blend.")
    try:
        return directed_edits(predictor, canonical(body.smiles), body.more, body.less, body.k, confidence)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

@app.post("/feedback", status_code=202)
def flag_prediction(body: feedback.Flag):
    """Accept an unverified descriptor flag for private review."""
    if body.model != predictor.name:
        raise HTTPException(409, "The model changed. Run the prediction again.")
    if body.label not in predictor.labels:
        raise HTTPException(422, "Unknown descriptor.")
    smi = canonical(body.smiles)
    # Preserve stereochemistry and fragments, but discard names and input formatting.
    structure = Chem.MolToSmiles(Chem.MolFromSmiles(body.smiles))
    try:
        feedback.submit(body, structure, smi, VERSION)
    except (sqlite3.Error, OSError, OverflowError) as exc:
        raise HTTPException(503, "Feedback storage unavailable. Please try again later.") from exc
    return {"status": "accepted"}


@app.get("/ingredients")
def ingredients(smiles: str):
    """Look up public ChEBI flavouring and fragrance annotations without model inference."""
    canonical(smiles)  # Apply the same input limits while retaining the submitted structure.
    return ingredient_context(smiles)


@app.post("/predict")
def predict(body: PredictIn):
    smi = canonical(body.smiles)
    parts = None
    if confidence and predictor.name.startswith("blend4"):
        parts = predictor.predict_parts([smi])
        p = predictor.combine(parts)[0]
    else:
        p = predictor.predict(smi)
    top = np.argsort(-p)[: body.top_k]
    support = agreement(predictor.labels, top[0], {k: v[0] for k, v in parts.items()}) if parts else None
    i = predictor.index.get(smi)
    fams = sorted(((f, max(js, key=lambda j: p[j])) for f, js in FAMILIES.items()), key=lambda x: -p[x[1]])
    return {"smiles": smi, "model": predictor.name,
            "labels": [{"label": predictor.labels[j], "probability": round(float(p[j]), 4)} for j in top],
            "likely_labels": [predictor.labels[j] for j in np.flatnonzero(p >= confidence.threshold)[np.argsort(-p[p >= confidence.threshold])]]
                             if confidence and predictor.name.startswith(("chemprop", "blend4")) else None,
            "confidence": confidence(smi, probability=p[top[0]], support=support) if confidence else None,
            "perception": perception(smi) if perception else None,
            "ingredients": ingredient_context(body.smiles),
            "families": [{"family": f, "probability": round(float(p[j]), 4), "top_label": predictor.labels[j]} for f, j in fams],
            "in_dataset": i is not None,
            "known_labels": [l for l, y in zip(predictor.labels, predictor.true[i]) if y] if i is not None else None}

@app.get("/neighbours")
def neighbours(smiles: str, k: int = Query(5, ge=1, le=50)):
    smi = canonical(smiles)
    xy, in_data = predictor.place(smi)
    return {"smiles": smi, "xy": xy, "xy_is_estimate": xy is not None and not in_data,
            "neighbours": [{"smiles": s, "similarity": round(v, 4), "labels": l, "xy": p}
                           for s, v, l, p in predictor.neighbours(smi, k)]}

@app.get("/map")
def odour_map():
    """2D map (UMAP of the learned embedding) of all 4,919 training molecules, plus which points carry each label."""
    if predictor.xy is None: raise HTTPException(status_code=404, detail="no map for this model")
    return {"points": [[round(float(x), 3), round(float(y), 3)] for x, y in predictor.xy], "smiles": predictor.smiles,
            "labels": {l: np.flatnonzero(predictor.true[:, j]).tolist() for j, l in enumerate(predictor.labels)}}

@app.get("/depict")
def depict(smiles: str, size: int = Query(240, ge=80, le=600), dark: bool = False,
           site: int | None = Query(None, ge=0)):
    smi = canonical(smiles)
    d = rdMolDraw2D.MolDraw2DSVG(size, size)
    if dark: rdMolDraw2D.SetDarkMode(d.drawOptions())
    d.drawOptions().clearBackground = False
    mol = Chem.MolFromSmiles(smi)
    if site is not None and site >= mol.GetNumAtoms():
        raise HTTPException(422, "Invalid atom index")
    d.DrawMolecule(mol, highlightAtoms=[] if site is None else [site])
    d.FinishDrawing()
    return Response(d.GetDrawingText(), media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

@app.get("/explain")
def explain(smiles: str, label: str, dark: bool = False, size: int = Query(300, ge=120, le=600)):
    """Which atoms raise or lower one label's prediction (occlusion: delete each atom, re-predict; api/explain.py).
    Checked in results/attribution.md: on unseen molecules the top atom sits on the textbook group 87% of the time
    (chance 27%)."""
    if not hasattr(predictor, "logits_many"): raise HTTPException(status_code=404, detail="explanations need the Chemprop model")
    if label not in predictor.labels: raise HTTPException(status_code=422, detail=f"unknown label {label!r}")
    from api.explain import occlusion, draw
    smi = canonical(smiles); j = predictor.labels.index(label)
    scores, failed = occlusion(predictor.logits_many, smi, j)
    mol = Chem.MolFromSmiles(smi)
    return {"smiles": smi, "label": label, "probability": round(float(predictor.predict(smi)[j]), 4), "method": "occlusion",
            "atoms": [{"index": a.GetIdx(), "symbol": a.GetSymbol(), "score": round(float(scores[a.GetIdx()]), 3)} for a in mol.GetAtoms()],
            "unscored_atoms": failed, "svg": draw(smi, scores, size, dark)}

@app.get("/search")
def search(include: str, exclude: str = "", k: int = Query(20, ge=1, le=100), recorded_only: bool = False):
    """Known molecules that smell of every `include` label and none of the `exclude` labels (comma-separated).
    Molecules whose recorded labels match come first; all are ranked by the model's joint predicted probability, so
    the rest are suggestions the records don't (yet) confirm."""
    if smell_index is None: raise HTTPException(status_code=404, detail="search assets missing (api/build_search_assets.py)")
    inc, exc = label_list(include, "include"), label_list(exclude, "exclude")
    if not inc: raise HTTPException(status_code=422, detail="give at least one label to include")
    n, hits = smell_index.search(inc, exc, k, recorded_only)
    return {"include": inc, "exclude": exc, "recorded_matches": n, "results": hits}

@app.get("/substitutes")
def substitutes(smiles: str, k: int = Query(10, ge=1, le=50), max_similarity: float = Query(0.4, gt=0, le=1)):
    """Known molecules predicted to smell like this one but built differently (Tanimoto below `max_similarity`),
    ranked by how well their recorded labels match this molecule's predicted profile (rare labels weigh more)."""
    if smell_index is None: raise HTTPException(status_code=404, detail="search assets missing (api/build_search_assets.py)")
    smi = canonical(smiles)
    thr = confidence.threshold if confidence else 0.25
    return {"smiles": smi, "max_similarity": max_similarity,
            "substitutes": smell_index.substitutes(smi, predictor.predict(smi), k, max_similarity, thr)}

MAX_CSV_ROWS, MAX_CSV_BYTES = 5000, 2_000_000

@app.post("/predict_csv", response_class=Response,
          openapi_extra={"requestBody": {"content": {"text/csv": {"schema": {"type": "string"}}}, "required": True}})
async def predict_csv(request: Request, probabilities: bool = False):
    """Batch prediction. Send a CSV as the request body (Content-Type: text/csv) with a `smiles` column (otherwise the
    first column is used), up to 5,000 rows. Returns a CSV, one row per input row in the same order: canonical SMILES,
    an error message for unparseable rows, likely labels, top 5, families, similarity to the training set and, with
    probabilities=true, all 138 probabilities.  curl -X POST --data-binary @mols.csv -H 'Content-Type: text/csv' .../predict_csv"""
    body = await request.body()
    from starlette.concurrency import run_in_threadpool
    output = await run_in_threadpool(predict_csv_bytes, body, probabilities)
    return Response(output, media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="smell_predictions.csv"'})


def predict_csv_bytes(body: bytes, probabilities: bool = False) -> bytes:
    """Shared by the CLI and the API. Preserve row order and individual errors."""
    import csv, io
    if len(body) > MAX_CSV_BYTES: raise HTTPException(status_code=413, detail=f"CSV larger than {MAX_CSV_BYTES // 1_000_000} MB")
    try: rows = list(csv.reader(io.StringIO(body.decode("utf-8-sig"))))
    except (UnicodeDecodeError, csv.Error) as e: raise HTTPException(status_code=422, detail=f"couldn't read CSV: {e}")
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows: raise HTTPException(status_code=422, detail="empty CSV")
    head = [c.strip().lower() for c in rows[0]]
    col = head.index("smiles") if "smiles" in head else 0
    has_header = "smiles" in head or Chem.MolFromSmiles(rows[0][0].strip() if rows[0] else "") is None
    data = [r[col].strip() if len(r) > col else "" for r in (rows[1:] if has_header else rows)]
    if len(data) > MAX_CSV_ROWS: raise HTTPException(status_code=413, detail=f"more than {MAX_CSV_ROWS} rows")
    canon, errors = [], []
    for x in data:
        try: canon.append(canonical(x)); errors.append("")
        except HTTPException as e: canon.append(None); errors.append(e.detail)
    ok = [i for i, c in enumerate(canon) if c]
    uniq = list(dict.fromkeys(canon[i] for i in ok))
    if hasattr(predictor, "predict_many"):
        P = np.concatenate([predictor.predict_many(uniq[i:i + 256]) for i in range(0, len(uniq), 256)]) if uniq else np.zeros((0, len(predictor.labels)))
    else:
        P = np.array([predictor.predict(u) for u in uniq])
    prob = dict(zip(uniq, P))
    thr = confidence.threshold if confidence else 0.5
    out = io.StringIO(); w = csv.writer(out)
    w.writerow(["input", "smiles", "error", "in_dataset", "known_labels", "likely_labels", "top_5", "top_families",
                "max_train_similarity", "novelty"] + (list(predictor.labels) if probabilities else []))
    for x, c, err in zip(data, canon, errors):
        if not c: w.writerow([x, "", err] + [""] * 7 + ([""] * len(predictor.labels) if probabilities else [])); continue
        p = prob[c]; i = predictor.index.get(c); conf = confidence(c) if confidence else None
        order = np.argsort(-p)
        fams = sorted(((f, max(p[j] for j in js)) for f, js in FAMILIES.items()), key=lambda t: -t[1])[:3]
        w.writerow([x, c, "", i is not None, ";".join(l for l, y in zip(predictor.labels, predictor.true[i]) if y) if i is not None else "",
                    ";".join(predictor.labels[j] for j in order if p[j] >= thr), ";".join(f"{predictor.labels[j]}:{p[j]:.2f}" for j in order[:5]),
                    ";".join(f"{f}:{v:.2f}" for f, v in fams), conf["max_train_similarity"] if conf else "", conf["level"] if conf else ""]
                   + ([f"{v:.4f}" for v in p] if probabilities else []))
    return out.getvalue().encode("utf-8")

@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(HERE / "static/index.html")
