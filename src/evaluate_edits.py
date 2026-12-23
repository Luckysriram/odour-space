"""Check edit rankings on catalogue neighbours outside the served model's training set."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.edits import enumerate_edits, MAX_EDITS


def audit():
    with np.load(ROOT / "api/chemprop_assets.npz") as a, np.load(ROOT / "api/search_assets.npz") as b:
        smiles = a["smiles"].tolist()
        y = a["true"].astype(int)
        scores = b["P"].astype(float)
        outside = ~b["train"]
    index = {s:i for i,s in enumerate(smiles) if outside[i]}
    pairs, counts = set(), Counter()
    ranking = []
    for s, i in index.items():
        try:
            edits = enumerate_edits(s)
        except ValueError:
            counts["unsupported"] += 1
            continue
        counts["generated"] += len(edits)
        counts["capped_queries"] += int(len(edits) > MAX_EDITS)
        counts["no_edits"] += int(not edits)
        neighbours = [index[e.smiles] for e in edits[:MAX_EDITS] if e.smiles in index]
        for j in neighbours:
            pairs.add(tuple(sorted((i,j))))
        if len(neighbours) < 2:
            continue
        # Compare top-ranked vs uniform neighbour for each available newly recorded label.
        # Condition on a choice between a match and a nonmatch, excluding labels on the query.
        targets = y[neighbours]
        eligible = (y[i] == 0) & (targets.max(0) != targets.min(0))
        for col in np.flatnonzero(eligible):
            p = scores[neighbours,col]
            if p.max() - scores[i,col] >= 0.001:
                ranking.append((targets[p == p.max(),col].mean(), targets[:,col].mean()))
    if not pairs or not ranking:
        raise ValueError("No eligible pairs")
    changes = np.array([(scores[j]-scores[i]) * (y[j]-y[i]) for i,j in sorted(pairs)])
    differing = sum(int(np.count_nonzero(y[i] != y[j])) for i,j in pairs)
    return dict(heldout=len(index), **counts, unique_pairs=len(pairs), differing_labels=differing,
                correct=int((changes > 0).sum()), ties=int(differing-np.count_nonzero(changes)),
                ranking_queries=len(ranking), top_hit=float(np.mean(ranking,axis=0)[0]),
                random_hit=float(np.mean(ranking,axis=0)[1]))


if __name__ == "__main__":
    result = json.dumps(audit(),indent=2)
    print(result)
    (ROOT / "results/phase8/edits.json").write_text(result+"\n")
