"""Phase 8 step 34. Offline evaluation only. Run python src/mixtures.py from the repo root."""
import hashlib
import json
import sys
from collections import defaultdict
from itertools import combinations_with_replacement
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

from vocab_labels import flat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/external/mixtures"
OUT = ROOT / "results/phase8/mixtures"
SEED = 34


def inputs():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, meta in json.loads((OUT / "inputs.json").read_text()).items():
        path = DATA / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(meta["url"], timeout=90) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError(f"Unexpected data in {name}")
        if not path.exists():
            path.write_bytes(data)


def weighted_profile(profiles, weights=None):
    p = np.asarray(profiles, dtype=float)
    w = np.ones(len(p)) if weights is None else np.asarray(weights, dtype=float)
    if (p.ndim != 2 or w.shape != (len(p),) or not np.isfinite(p).all()
            or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0):
        raise ValueError("Expected a profile matrix and nonnegative weights with positive sum")
    return np.average(p, axis=0, weights=w)


def pair_features(a, b):
    """Permutation-invariant mean, absolute contrast and agreement by descriptor."""
    return np.concatenate([(a+b)*0.5, np.abs(a-b), a*b], axis=-1)


def blocks(pairs, seed=SEED):
    """Hold out both endpoint groups, covering every unordered pair exactly once."""
    unique = sorted({key for pair in pairs for key in pair})
    order = np.random.default_rng(seed).permutation(len(unique))
    group = {key: int(g % 5) for key, g in zip(unique, order)}
    ids = np.sort(np.array([[group[a], group[b]] for a, b in pairs]), axis=1)
    for a, b in combinations_with_replacement(range(5), 2):
        test = (ids[:, 0] == a) & (ids[:, 1] == b)
        if test.any():
            train = ~np.isin(ids, [a, b]).any(axis=1)
            if not train.any():
                raise ValueError("Insufficient independent training pairs")
            yield (a, b), train, test


def profiles(smiles):
    with np.load(ROOT / "api/chemprop_assets.npz") as catalog, np.load(ROOT / "api/search_assets.npz") as assets:
        labels = catalog["labels"].tolist()
        p = dict(zip(catalog["smiles"], assets["P"].astype(np.float32)))
    missing = sorted(set(smiles) - p.keys())
    if missing:
        graph = ROOT / "dist/smell-blend.onnx"
        if graph.exists():
            from api.onnx_predictor import OnnxPredictor
            model = OnnxPredictor(graph)
        else:
            from api.blend_predictor import BlendPredictor
            from api.chemprop_predictor import ChempropPredictor
            folder = ROOT / "api/models"
            cp = ChempropPredictor(folder / "chemprop", ROOT / "api/chemprop_assets.npz")
            model = BlendPredictor(cp, folder)
        if labels != model.labels:
            raise ValueError("Mismatched profile labels")
        p.update(zip(missing, model.predict_many(missing)))
    return labels, p, len(missing)


def ridge_oof(pairs, x, y, alpha, seed):
    out = np.full(y.shape, np.nan)
    for _, train, test in blocks(pairs, seed):
        out[test] = Ridge(alpha=alpha).fit(x[train], y[train]).predict(x[test])
    if not np.isfinite(out).all():
        raise ValueError("Missing held-out predictions")
    return out


def regression_scores(y, pred):
    return dict(mae=float(np.abs(y-pred).mean()), rmse=float(np.sqrt(np.mean((y-pred)**2))),
                spearman=float(spearmanr(y, pred).statistic))


def ma_panel(cid, p, seed):
    d = pd.read_csv(DATA / "behavior.csv")
    # Average repeats and assessors before splitting. Align individual ratings to sorted CIDs.
    a, b = d["Stimulus A"], d["Stimulus B"]
    index = [np.minimum(a,b).rename("a"), np.maximum(a,b).rename("b")]
    for prefix in ("I", "P"):
        u, v = d[prefix+"A"], d[prefix+"B"]
        d[prefix+"A"], d[prefix+"B"] = np.where(a <= b, u, v), np.where(a <= b, v, u)
    means = d.groupby(index)[["IA","IB","PA","PB","IAB","PAB"]].mean()
    pairs = [(cid[i], cid[j]) for i,j in means.index]
    a, b = [np.stack([p[pair[i]] for pair in pairs]) for i in range(2)]
    comp = [means[cols].to_numpy() for cols in (["IA","PA"],["IB","PB"])]
    measured = (comp[0]+comp[1])/2
    y = means[["IAB","PAB"]].to_numpy()
    # Fixed penalties; measured input models require human single-odor scores at test time.
    methods = {
        "panel_average": measured,
        "panel_calibrated": ridge_oof(pairs, measured, y, 1, seed),
        "panel_pair": ridge_oof(pairs, pair_features(*comp), y, 10, seed),
        "profile_average_ridge": ridge_oof(pairs, (a+b)/2, y, 10, seed),
        "profile_pair_ridge": ridge_oof(pairs, pair_features(a,b), y, 10, seed),
    }
    return dict(rows=len(d), pairs=len(y), structures=len(set(cid.values())),
                scores={task:{k:regression_scores(y[:,i], v[:,i]) for k,v in methods.items()}
                        for i,task in enumerate(["intensity","pleasantness"])})


def snitz_data():
    d = pd.read_csv(DATA / "snitz_behavior.csv")
    raw = pd.read_csv(DATA / "snitz_molecules.csv").set_index("CID").IsomericSMILES
    def key(field):
        mix = tuple(sorted(flat(raw.loc[int(x)]) for x in field.split(",")))
        return mix
    grouped = defaultdict(list)
    for row in d.itertuples():
        a, b = key(row.StimulusA), key(row.StimulusB)
        if a != b and max(len(a),len(b)) > 1:
            grouped[tuple(sorted((a,b)))].append(row.Similarity)
    return sorted(grouped), np.array([np.mean(grouped[k]) for k in sorted(grouped)])


def snitz(pairs, y, p, seed):
    def vector(mix):
        return weighted_profile([p[m] for m in mix])
    a,b = [np.stack([vector(pair[i]) for pair in pairs]) for i in range(2)]
    cos = (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    sizes = np.sort(np.array([[len(x),len(y)] for x,y in pairs]),axis=1)
    overlap = [len(set(x)&set(y))/len(set(x)|set(y)) for x,y in pairs]
    context = np.column_stack([np.log(sizes),overlap])
    summaries = np.column_stack([cos, context, np.linalg.norm(a-b,axis=1)])
    methods = {"cosine":100*cos, "calibrated_cosine":ridge_oof(pairs,cos[:,None],y,0.01, seed),
               "size_overlap_only":ridge_oof(pairs,context,y,0.1, seed),
               "mixture_ridge":ridge_oof(pairs,summaries,y,0.1, seed)}
    return dict(comparisons=len(y),max_components=int(sizes.max()),
                scores={k:regression_scores(y,v) for k,v in methods.items()})


def load_pairs():
    raw = json.loads((DATA / "full.json").read_bytes())
    smi = {s:flat(s) for s in sorted({r[k] for r in raw for k in ["mol1","mol2"]})}
    groups = defaultdict(set)
    for r in raw:
        a,b = smi[r["mol1"]],smi[r["mol2"]]
        if a and b and a != b:
            groups[tuple(sorted((a,b)))].update(r["blend_notes"])
    return len(raw), groups


def descriptor_metrics(y, pred, labels):
    rows = []
    for j,label in enumerate(labels):
        target = y[:,j]
        if 0 < target.sum() < len(y):
            rows.append(dict(label=label, positives=int(target.sum()),
                             ap=average_precision_score(target,pred[:,j]),
                             roc=roc_auc_score(target,pred[:,j])))
    return pd.DataFrame(rows).set_index("label")


def descriptors(groups, labels, p):
    shared = sorted(set(labels).intersection(set().union(*groups.values())))
    index = {l:i for i,l in enumerate(shared)}
    pairs = sorted(k for k,v in groups.items() if index.keys() & v)
    y = np.zeros((len(pairs),len(shared)),np.uint8)
    for i,pair in enumerate(pairs):
        for l in groups[pair] & index.keys():
            y[i,index[l]] = 1
    base = np.empty(y.shape,np.float32)
    local = np.empty_like(base)
    learned = np.empty_like(base)
    mean_ridge = np.empty_like(base)
    columns = [labels.index(l) for l in shared]
    # Reuse normal equations from disjoint blocks. No held-out ingredient enters a fit.
    stats = {}
    splits = list(blocks(pairs))
    def design(test):
        selected = [pairs[k] for k in np.flatnonzero(test)]
        a,b = [np.stack([p[pair[i]] for pair in selected]) for i in range(2)]
        return np.column_stack([np.ones(len(a)),pair_features(a,b)])
    for key,_,test in splits:
        x = design(test)
        stats[key] = x.T @ x, x.T @ y[test]
        base[test] = x[:,np.array(columns)+1]
    for key,train,test in splits:
        keys = [other for other in stats if set(key).isdisjoint(other)]
        xx,xy = [sum(stats[k][i] for k in keys) for i in range(2)]
        if int(xx[0,0]) != train.sum():
            raise ValueError("Training blocks inconsistent")
        x = design(test)
        # Diagnostic: each label uses only its own mean, contrast and product.
        for j,col in enumerate(columns):
            idx = [0] + [1 + col + k*len(labels) for k in range(3)]
            weights = np.linalg.solve(xx[np.ix_(idx,idx)] + np.diag([0.,10.,10.,10.]), xy[idx,j])
            local[test,j] = x[:,idx] @ weights
        for dest, n in [(mean_ridge,len(labels)+1),(learned,x.shape[1])]:
            penalty = np.eye(n)*10
            penalty[0,0] = 0
            dest[test] = x[:,:n] @ np.linalg.solve(xx[:n,:n]+penalty,xy[:n])
    tables = {}
    scores = {}
    for name, pred in [("average",base),("mean_ridge",mean_ridge),("pair_ridge",learned),("local_ridge",local)]:
        t = descriptor_metrics(y,pred,shared)
        scores[name] = dict(macro_ap=t.ap.mean(),macro_roc=t.roc.mean(),
                            top1=float(y[np.arange(len(y)),pred.argmax(1)].mean()))
        tables[name] = t[["ap","roc"]].add_prefix(name+"_")
    pd.concat([t.positives,*tables.values()],axis=1).to_csv(OUT / "descriptors.csv")
    return dict(pairs=len(pairs),components=len(set(s for k in pairs for s in k)),
                labels=len(shared),scores=scores)


def main():
    inputs()
    raw, groups = load_pairs()
    ma = pd.read_csv(DATA / "molecules.csv").set_index("CID").IsomericSMILES.map(flat).to_dict()
    pairs,y = snitz_data()
    molecules = set(ma.values()) | {s for k in groups for s in k} | {s for k in pairs for mix in k for s in mix}
    labels,p,missing = profiles(molecules)
    rows = []
    for seed in range(SEED, SEED+10):
        panel, similarity = ma_panel(ma,p,seed), snitz(pairs,y,p,seed)
        if seed == SEED:
            result = dict(seed=SEED, extra_profiles=missing, ma=panel, snitz=similarity)
        for task, methods in {**panel["scores"], "similarity":similarity["scores"]}.items():
            for name, scores in methods.items():
                rows.append(dict(seed=seed, task=task, method=name, **scores))
    pd.DataFrame(rows).to_csv(OUT / "panel_splits.csv", index=False)
    print(json.dumps(result,indent=2),flush=True)
    result["sisson"] = dict(raw=raw, unique_valid=len(groups), **descriptors(groups,labels,p))
    print(result["sisson"])
    (OUT / "metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
