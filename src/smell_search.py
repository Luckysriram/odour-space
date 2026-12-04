"""Phase 6, steps 22-23: search known molecules by smell, and find substitutes (similar smell, different structure).
Evaluated only on molecules the served model never trained on (random_s0 val + test, 984), where predictions are real.
  22. Queries: every label, frequent label pairs, and 'A but not B' pairs. Molecules are ranked by the joint predicted
      probability of the query (product over include labels of p, over exclude labels of 1-p). Precision@10 against
      their recorded labels, vs the base rate (a random pick).
  23. For each unseen molecule, candidates are the training molecules with Tanimoto < 0.4 to it (different structure).
      Rank them several ways and score the top 5 by label Jaccard with the query's recorded labels.
Writes results/smell_search.md.  Usage: python src/smell_search.py   (after python api/build_search_assets.py)"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
MAX_TAN, TOP = 0.4, 5
rng = np.random.default_rng(0)

def query_score(P, inc, exc):
    e = 1e-6
    return np.log(P[:, inc] + e).sum(1) + np.log(1 - P[:, exc] + e).sum(1)

def cosine(A, B):
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9); B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return A @ B.T

def jaccard(a, b):
    u = (a | b).sum(); return (a & b).sum() / u if u else 0.0

if __name__ == "__main__":
    a = np.load(ROOT / "api/chemprop_assets.npz"); s = np.load(ROOT / "api/search_assets.npz")
    labels = [str(x) for x in a["labels"]]; smiles = [str(x) for x in a["smiles"]]
    Y, P, emb, train = a["true"].astype(bool), s["P"].astype(np.float32), a["emb"].astype(np.float32), s["train"]
    H, T = np.flatnonzero(~train), np.flatnonzero(train)
    YH, PH = Y[H], P[H]

    # ---- 22. search
    n = YH.sum(0); common = [j for j in range(len(labels)) if n[j] >= 5]
    queries = [("one label", [j], []) for j in common]
    for i, j in itertools.combinations(common, 2):
        both = (YH[:, i] & YH[:, j]).sum(); only = (YH[:, i] & ~YH[:, j]).sum()
        if both >= 5: queries.append(("two labels", [i, j], []))
        if only >= 5 and YH[:, j].sum() >= 20 and (YH[:, i] & YH[:, j]).sum() >= 5: queries.append(("A but not B", [i], [j]))
    rows = []
    for kind, inc, exc in queries:
        hit = YH[:, inc].all(1) & ~YH[:, exc].any(1)
        top = np.argsort(-query_score(PH, inc, exc))[:10]
        rows.append({"query type": kind, "query": " + ".join(labels[i] for i in inc) + "".join(f" − {labels[j]}" for j in exc),
                     "p@10": hit[top].mean(), "base rate": hit.mean(), "matches": int(hit.sum())})
    q = pd.DataFrame(rows)
    q22 = q.groupby("query type", sort=False).agg(queries=("query", "size"), precision_at_10=("p@10", "mean"),
                                                    base_rate=("base rate", "mean"), median_matches=("matches", "median")).round(3)
    examples = q[q["query type"] != "one label"].sort_values("matches", ascending=False).head(8).round(2)

    # ---- 23. substitutes
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(x)) for x in smiles]
    idf = np.log(len(Y) / (Y.sum(0) + 1))
    sims = {"predicted profile (cosine)": cosine(PH, P[T]),
            "predicted profile, rare labels weighted (IDF cosine)": cosine(PH * idf, P[T] * idf),
            "query prediction vs candidate's recorded labels (IDF cosine)": cosine(PH * idf, Y[T] * idf),
            "learned embedding (cosine)": cosine(emb[H], emb[T])}
    keys = list(sims) + ["most similar structure under the cap", "random"]
    caps = {f"Tanimoto < {MAX_TAN}": MAX_TAN, "Tanimoto < 0.25": 0.25, "no structure cap": 9}
    store = {c: {k: [] for k in keys} for c in caps}
    n_cands = {c: [] for c in caps}
    for qi, h in enumerate(H):
        tan = np.array(DataStructs.BulkTanimotoSimilarity(fps[h], [fps[t] for t in T]))
        for cname, cap in caps.items():
            cand = np.flatnonzero(tan < cap); n_cands[cname].append(len(cand))
            if len(cand) < TOP: continue
            orders = {k: cand[np.argsort(-v[qi, cand])[:TOP]] for k, v in sims.items()}
            orders["most similar structure under the cap"] = cand[np.argsort(-tan[cand])[:TOP]]
            orders["random"] = rng.choice(cand, TOP, replace=False)
            for k, o in orders.items():
                store[cname][k].append(np.mean([jaccard(Y[h], Y[T[c]]) for c in o]))
    q23 = pd.DataFrame({f"label Jaccard, top {TOP}, {c}": {k: np.mean(v) for k, v in d.items()} for c, d in store.items()}).round(3)
    q23.index.name = "ranking"
    q23 = q23.rename(index={"most similar structure under the cap": "most similar structure (Tanimoto)"})

    # ---- musk example: substitutes for macrocyclic musks
    def macro(m): return any(len(r) >= 12 for r in Chem.GetSymmSSSR(Chem.MolFromSmiles(m)))
    musk = labels.index("musk"); best = "query prediction vs candidate's recorded labels (IDF cosine)"
    mrows = []
    for qi, h in enumerate(H):
        if not (Y[h, musk] and macro(smiles[h])): continue
        tan = np.array(DataStructs.BulkTanimotoSimilarity(fps[h], [fps[t] for t in T])); ok = np.flatnonzero(tan < MAX_TAN)
        top = ok[np.argsort(-sims[best][qi, ok])[:10]]
        mrows.append({"query": smiles[h], "musks in top 10": int(Y[T[top], musk].sum()),
                      "non-macrocyclic musks in top 10": int(sum(Y[T[c], musk] and not macro(smiles[T[c]]) for c in top))})
    mk = pd.DataFrame(mrows)

    md = ["# Smell search and substitutes (phase 6, steps 22–23)", "",
          f"Served model's predicted profiles (`api/search_assets.npz`). Evaluated on the {len(H)} molecules it never trained on (random_s0 val + test).", "",
          "## 22. Search by smell", "",
          "Rank the unseen molecules by the joint predicted probability of the query; precision@10 = share of the top 10 whose recorded labels satisfy the query.", "",
          q22.to_markdown(), "", "Largest multi-label queries:", "", examples.to_markdown(index=False), "",
          "## 23. Substitutes: similar smell, different structure", "",
          "Each unseen molecule is a query; candidates are training molecules under a Tanimoto cap to it (median candidates per query: " + ", ".join(f"{c} {int(np.median(v))}" for c, v in n_cands.items()) + "). "
          f"Score = mean label Jaccard between the query's recorded labels and the top {TOP} candidates'.", "",
          q23.to_markdown(), "",
          f"Macrocyclic musks among the unseen molecules ({len(mk)}), top 10 substitutes by '{best}':", "",
          mk.to_markdown(index=False) if len(mk) else "(none)", ""]
    open(ROOT / "results/smell_search.md", "w").write("\n".join(md))
    print("\n".join(md))
