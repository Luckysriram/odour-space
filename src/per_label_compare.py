"""Phase 4 step 13: per-label test ROC-AUC, model A vs model B, from saved prediction files.
For each split, per-label AUC is averaged over seeds 0-2 (a label counts only on seeds where the test set has both classes).
Writes results/per_label_<A>_vs_<B>.csv and results/per_label_delta_<A>_vs_<B>.png, and prints
win/loss counts, a sign test, the biggest gains and losses, and how the gain depends on label frequency.
Usage: python src/per_label_compare.py [--a chemprop_tuned] [--b logreg_desc]"""
import argparse
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

def per_label(model, kind, seed):
    te = pd.read_csv(f"data/splits/{kind}_s{seed}_test.csv"); labels = [c for c in te.columns if c != "smiles"]
    P = pd.read_csv(f"results/{model}_{kind}_s{seed}_preds.csv")
    assert (P.smiles.values == te.smiles.values).all(), f"{model} {kind} s{seed}: test molecules differ"
    roc, pr = {}, {}
    for l in labels:
        y = te[l].values
        if 0 < y.sum() < len(y):
            roc[l] = roc_auc_score(y, P[l].values); pr[l] = average_precision_score(y, P[l].values)
    return pd.Series(roc), pd.Series(pr), te[labels].sum()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--a", default="chemprop_tuned"); ap.add_argument("--b", default="logreg_desc")
    a = ap.parse_args()
    total = pd.read_csv("data/clean.csv").drop(columns="smiles").sum()
    cols, fig, axes = {}, *plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, kind in zip(axes, ("random", "scaffold")):
        ra, rb, pa, pb, npos = [], [], [], [], []
        for s in (0, 1, 2):
            r1, p1, n = per_label(a.a, kind, s); r2, p2, _ = per_label(a.b, kind, s)
            ra.append(r1); rb.append(r2); pa.append(p1); pb.append(p2); npos.append(n)
        A, B = pd.concat(ra, axis=1).mean(axis=1), pd.concat(rb, axis=1).mean(axis=1)
        cols[f"{kind}_{a.a}"], cols[f"{kind}_{a.b}"] = A, B
        cols[f"{kind}_roc_delta"] = A - B
        cols[f"{kind}_pr_delta"] = pd.concat(pa, axis=1).mean(axis=1) - pd.concat(pb, axis=1).mean(axis=1)
        cols[f"{kind}_test_pos"] = pd.concat(npos, axis=1).mean(axis=1)
        d = (A - B).dropna(); wins, losses = int((d > 0).sum()), int((d < 0).sum())
        p = binomtest(wins, wins + losses).pvalue
        rho, rp = spearmanr(total[d.index], d)
        print(f"\n=== {kind}: {a.a} vs {a.b}, {len(d)} labels ===")
        print(f"ROC better on {wins}, worse on {losses} (sign test p = {p:.2g}); median delta {d.median():+.4f}")
        print(f"Spearman(label frequency, ROC delta) = {rho:+.2f} (p = {rp:.2g})")
        for lo, hi in ((0, 50), (50, 150), (150, 10_000)):
            m = (total[d.index] >= lo) & (total[d.index] < hi)
            print(f"  labels with {lo}-{hi if hi < 10_000 else '...'} positives: n={m.sum():3d}, mean ROC delta {d[m].mean():+.4f}, better on {(d[m] > 0).sum()}")
        print("biggest gains:", ", ".join(f"{l} {v:+.3f}" for l, v in d.nlargest(8).items()))
        print("biggest losses:", ", ".join(f"{l} {v:+.3f}" for l, v in d.nsmallest(8).items()))
        ax.scatter(total[d.index], d, s=12, c=np.where(d > 0, "#2a78b5", "#c4553a"))
        for l in list(d.nlargest(4).index) + list(d.nsmallest(4).index):
            ax.annotate(l, (total[l], d[l]), fontsize=7, xytext=(3, 2), textcoords="offset points")
        ax.axhline(0, c="k", lw=0.6); ax.set_xscale("log"); ax.set_xlabel("positives in full dataset (log)")
        ax.set_title(f"{kind}: better on {wins}/{wins + losses} labels (sign test p={p:.1g})", fontsize=10)
    axes[0].set_ylabel(f"test ROC-AUC, {a.a} minus {a.b}\n(mean over 3 seeds)")
    fig.tight_layout(); fig.savefig(f"results/per_label_delta_{a.a}_vs_{a.b}.png", dpi=150)
    df = pd.DataFrame(cols); df.insert(0, "positives_total", total[df.index])
    df.sort_values("scaffold_roc_delta", ascending=False).round(4).to_csv(f"results/per_label_{a.a}_vs_{a.b}.csv")
    print(f"\nsaved results/per_label_{a.a}_vs_{a.b}.csv and .png")
