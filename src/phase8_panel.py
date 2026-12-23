"""Evaluate the shipped blend separately from the new cross-validation benchmark."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from dravnieks_eval import MAP
from masked_labels import build_mask
from phase8 import OUT, DATA, catalog, calibration
from vocab_labels import flat


def correlations(a, b):
    x, y = rankdata(a, axis=0), rankdata(b, axis=0)
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    scale = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    return np.divide((x*y).sum(axis=0), scale, out=np.full(len(scale), np.nan), where=scale > 0)


def bootstrap(a, b, repeats=2000):
    """Resample whole molecules, preserving dependence across descriptors."""
    rng = np.random.default_rng(8)
    point = correlations(a, b)
    draws = []
    for _ in range(repeats):
        i = rng.integers(len(a), size=len(a))
        draws.append(correlations(a[i], b[i]))
    draws = np.asarray(draws)
    table = pd.DataFrame({"rho": point, "valid_draws": np.isfinite(draws).sum(axis=0)})
    table.loc["macro"] = [np.nanmean(point), np.isfinite(draws).any(axis=1).sum()]
    table[["low", "high"]] = np.nanquantile(
        np.column_stack([draws, np.nanmean(draws, axis=1)]), [0.025, 0.975], axis=0).T
    return table


def panel():
    root = DATA / "dravnieks_1985"
    st = pd.read_csv(root / "stimuli.csv")
    st = st.loc[st.Conc == "high"].merge(pd.read_csv(root / "molecules.csv"), on="CID")
    st["smiles"] = st.IsomericSMILES.map(flat)
    return (st.merge(pd.read_csv(root / "behavior_1.csv"), on="Stimulus")
            .dropna(subset=["smiles"]).drop_duplicates("smiles").set_index("smiles"))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ["MODEL_KIND"] = "blend"
    from api.app import predictor

    df = catalog()
    train = set(json.loads(Path("api/confidence.json").read_text())["train_smiles"])
    test = pd.read_csv("results/chemeleon_r2_random_s0_preds.csv").smiles.tolist()
    if len(test) != 492 or len(set(test)) != 492 or train.intersection(test) or list(df.columns) != list(predictor.labels):
        raise ValueError("Unexpected served model split or label order")
    truth = df.loc[test].to_numpy()
    p = np.vstack([predictor.predict_many(test[i:i+32]) for i in range(0, len(test), 32)])
    known = build_mask(test, df.columns, truth)
    for suffix, mask in [("", np.ones_like(known)), ("_masked", known)]:
        r = calibration(truth, p, df.columns, mask)
        r.to_csv(OUT / f"blend_calibration{suffix}.csv", index=False)
        print(suffix, r[["ece", "brier"]].mean(), flush=True)

    d = panel()
    unseen = d.loc[~d.index.isin(train)]
    scores = pd.DataFrame(predictor.predict_many(unseen.index.tolist()), columns=df.columns)
    ci = bootstrap(scores[list(MAP)].to_numpy(), unseen[list(MAP.values())].to_numpy())
    ci.index = [*MAP, "macro"]
    ci.to_csv(OUT / "panel.csv", index_label="label")
    print(len(unseen), ci.loc["macro"])
