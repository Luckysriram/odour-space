"""Step 34 invariants. All fixtures are synthetic and require no data downloads."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mixtures as mix


def test_normalized_mixture():
    x = [[0., 1.], [1., 0.]]
    np.testing.assert_allclose(mix.weighted_profile(x), [.5, .5])
    np.testing.assert_allclose(mix.weighted_profile(x, [3, 1]), [.25, .75])
    np.testing.assert_allclose(mix.weighted_profile(x[::-1], [1, 3]), [.25, .75])


@pytest.mark.parametrize("weights", [[1], [-1,2], [0,0], [np.nan,1]])
def test_invalid_mixture_weights(weights):
    with pytest.raises(ValueError):
        mix.weighted_profile([[.5],[.25]], weights)


def test_features_are_symmetric():
    a, b = np.array([1.,.2]), np.array([0.,.4])
    np.testing.assert_array_equal(mix.pair_features(a,b), mix.pair_features(b,a))


def test_no_component_overlap():
    pairs = list(combinations(range(25), 2)) + [(1,0),(0,1)]
    seen = np.zeros(len(pairs))
    for _, train, test in mix.blocks(pairs):
        seen += test
        assert not set(np.array(pairs)[train].flat) & set(np.array(pairs)[test].flat)
        assert test[0] == test[-1] == test[-2]
    np.testing.assert_array_equal(seen, 1)


def test_test_targets_cannot_change_fit():
    pairs = list(combinations(range(15), 2))
    x = np.array(pairs)
    y = x.sum(axis=1)
    _, _, test = next(mix.blocks(pairs))
    altered = y.copy()
    altered[test] += 100
    np.testing.assert_allclose(mix.ridge_oof(pairs,x,y,1,34)[test],
                               mix.ridge_oof(pairs,x,altered,1,34)[test])


def test_block_fit_matches_direct_ridge(monkeypatch, tmp_path):
    monkeypatch.setattr(mix, "OUT", tmp_path)
    rng = np.random.default_rng(1)
    profiles = {k:rng.random(3) for k in range(20)}
    pairs = list(combinations(profiles,2))
    names = ["a","b","c"]
    groups = {pair:{names[i%3]} for i,pair in enumerate(pairs)}
    scores = mix.descriptors(groups,names,profiles)["scores"]
    x = np.stack([mix.pair_features(profiles[a],profiles[b]) for a,b in pairs])
    y = np.eye(3)[np.arange(len(pairs))%3]
    for name in ("mean_ridge","pair_ridge","local_ridge"):
        pred = np.zeros_like(y)
        for _,tr,te in mix.blocks(pairs):
            for j in range(3):
                cols = {"mean_ridge":slice(3), "pair_ridge":slice(None), "local_ridge":slice(j,None,3)}[name]
                pred[te,j] = Ridge(alpha=10).fit(x[tr,cols],y[tr,j]).predict(x[te,cols])
        score = mix.descriptor_metrics(y,pred,names)
        assert scores[name]["macro_ap"] == pytest.approx(score.ap.mean())
        assert scores[name]["macro_roc"] == pytest.approx(score.roc.mean())
