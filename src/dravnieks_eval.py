"""Phase 7, step 30: an independent panel. Dravnieks 1985 (Atlas of Odor Character Profiles; Pyrfume dravnieks_1985, in
data/external/, gitignored): a trained panel's applicability ratings for 146 descriptors on 138 molecules (higher
concentration used). 127 of its molecules are also in GS-LF, so it is not new chemistry; it is a second, independent
judgement of the same molecules.
For ~75 Dravnieks descriptors that match one of our labels, per descriptor, Spearman correlation across molecules between
Dravnieks applicability and:
  recorded   our GS-LF label (0/1): how far the two sources agree at all (a ceiling for anything trained on our labels)
  heldout    logreg_desc trained on GS-LF with *all* Dravnieks molecules removed: a genuine prediction for every molecule
  served     the served model (Chemprop + OpenPOM average), only on Dravnieks molecules outside its training set
Writes results/dravnieks_eval.md and results/dravnieks_eval.csv.  Usage: python src/dravnieks_eval.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from baseline import featurize, descriptors, DescriptorScaler
from vocab_labels import flat
ROOT = Path(__file__).resolve().parents[1]

MAP = {"fruity": "FRUITY,OTHER THAN CITRUS", "citrus": "FRUITY,CITRUS", "lemon": "LEMON", "grapefruit": "GRAPEFRUIT", "orange": "ORANGE",
       "pineapple": "PINEAPPLE", "grape": "GRAPE JUICE", "strawberry": "STRAWBERRY", "apple": "APPLE, FRUIT", "pear": "PEAR",
       "melon": "CANTALOUPE, HONEYDEW MELON", "peach": "PEACH FRUIT", "banana": "BANANA", "floral": "FLORAL", "rose": "ROSE",
       "violet": "VIOLETS", "lavender": "LAVENDER", "musk": "MUSK", "honey": "HONEY", "cherry": "CHERRY, BERRY", "berry": "CHERRY, BERRY",
       "almond": "ALMOND", "nutty": "NUTTY, WALNUT ETC.", "spicy": "SPICY", "clove": "CLOVE", "cinnamon": "CINNAMON", "tea": "TEA LEAVES",
       "cognac": "OAK WOOD,COGNAC", "woody": "WOODY, RESINOUS", "cedar": "CEDARWOOD", "mint": "MINTY, PEPPERMINT", "camphoreous": "CAMPHOR",
       "chocolate": "CHOCOLATE", "vanilla": "VANILLA", "sweet": "SWEET", "caramellic": "CARAMEL", "malty": "MALTY", "coconut": "COCONUT",
       "anisic": "ANISE, LICORICE", "alcoholic": "ALCOHOLIC", "ethereal": "ETHERISH, ANAESTHETIC", "solvent": "GASOLINE, SOLVENT",
       "pine": "TURPENTINE, PINE OIL", "geranium": "GERANIUM LEAVES", "celery": "CELERY", "vegetable": "FRESH GREEN VEGETABLES",
       "weedy": "CRUSHED WEEDS", "grassy": "CRUSHED GRASS", "green": "HERBAL, GREEN,CUTGRASS", "herbal": "HERBAL, GREEN,CUTGRASS",
       "cucumber": "RAW CUCUMBER", "hay": "HAY", "fermented": "FERMENTED, ROTTEN FRUIT", "soapy": "SOAPY", "leathery": "LEATHER",
       "musty": "MUSTY, EARTHY, MOLDY", "earthy": "MUSTY, EARTHY, MOLDY", "potato": "RAW POTATO", "mushroom": "MUSHROOM",
       "smoky": "BURNT,SMOKY", "burnt": "BURNT,SMOKY", "tobacco": "FRESH TOBACCO SMOKE", "coffee": "COFFEE", "medicinal": "MEDICINAL",
       "phenolic": "DISINFECTANT, CARBOLIC", "bitter": "BITTER", "pungent": "SHARP, PUNGENT, ACID", "sharp": "SHARP, PUNGENT, ACID",
       "sour": "SOUR, VINEGAR", "fishy": "FISHY", "oily": "OILY, FATTY", "fatty": "OILY, FATTY", "buttery": "BUTTERY, FRESH BUTTER",
       "popcorn": "POPCORN", "meaty": "MEATY ( COOKED,GOOD)", "cooked": "COOKED VEGETABLES", "sweaty": "SWEATY", "cheesy": "CHEESY",
       "sulfurous": "SULFIDIC", "garlic": "GARLIC, ONION", "onion": "GARLIC, ONION", "alliaceous": "GARLIC, ONION", "metallic": "METALLIC",
       "animal": "ANIMAL", "powdery": "DRY, POWDERY", "cooling": "COOL,COOLING", "warm": "WARM"}

def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.nan if a.std() == 0 or b.std() == 0 else spearmanr(a, b)[0]

if __name__ == "__main__":
    D = ROOT / "data/external/dravnieks_1985"
    st = pd.read_csv(D / "stimuli.csv"); mol = pd.read_csv(D / "molecules.csv"); b = pd.read_csv(D / "behavior_1.csv")
    st = st[st.Conc == "high"].merge(mol[["CID", "IsomericSMILES"]], on="CID")
    st["smiles"] = [flat(s) for s in st.IsomericSMILES]
    d = st[["Stimulus", "smiles"]].merge(b, on="Stimulus").dropna(subset=["smiles"]).drop_duplicates("smiles").reset_index(drop=True)
    gs = pd.read_csv(ROOT / "data/clean.csv"); labels = [c for c in gs.columns if c != "smiles"]
    in_gs = d.smiles.isin(set(gs.smiles)).values
    # held-out profile: train on GS-LF without any Dravnieks molecule
    tr = gs[~gs.smiles.isin(set(d.smiles))]
    ds = DescriptorScaler().fit(descriptors(tr.smiles))
    m = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=3000), n_jobs=-1).fit(np.hstack([featurize(tr.smiles), ds.transform(descriptors(tr.smiles))]), tr[labels].values)
    P_held = m.predict_proba(np.hstack([featurize(d.smiles), ds.transform(descriptors(d.smiles))]))
    rec = gs.set_index("smiles").reindex(d.smiles)[labels].values           # NaN for the molecules not in GS-LF
    # served model on molecules outside its training set
    sys.path.insert(0, str(ROOT))
    from api.app import predictor
    served_train = set(pd.read_csv(ROOT / "data/splits/random_s0_train.csv").smiles)
    outside = ~d.smiles.isin(served_train).values
    P_srv = predictor.predict_many(list(d.smiles[outside]))
    rows = []
    for lab, col in MAP.items():
        j = labels.index(lab); a = d[col].values
        rows.append({"label": lab, "dravnieks": col, "recorded": rho(rec[in_gs, j], a[in_gs]), "heldout": rho(P_held[:, j], a),
                     "served_outside_training": rho(P_srv[:, j], a[outside])})
    r = pd.DataFrame(rows); r.to_csv(ROOT / "results/dravnieks_eval.csv", index=False)
    summ = r[["recorded", "heldout", "served_outside_training"]].agg(["mean", "median"]).round(3)
    better = (r.heldout > r.recorded).sum()
    top = r.sort_values("heldout", ascending=False)
    md = ["# An independent panel: Dravnieks 1985 (phase 7, step 30)", "",
          f"{len(d)} molecules at the higher concentration ({in_gs.sum()} also in GS-LF, {(~in_gs).sum()} not); {len(MAP)} of our labels matched to a Dravnieks descriptor. "
          "Per label: Spearman correlation across molecules with Dravnieks applicability.", "",
          "- **recorded**: our GS-LF 0/1 label (molecules in GS-LF only): how far the two sources agree.",
          f"- **heldout**: logreg_desc trained on GS-LF with all {len(d)} Dravnieks molecules removed (all molecules).",
          f"- **served**: the served model, on the {outside.sum()} Dravnieks molecules outside its training set.", "",
          summ.to_markdown(), "", f"Held-out predictions correlate better with Dravnieks than our recorded labels do for {better} of {len(r)} labels.", "",
          "Best and worst labels (held-out):", "", pd.concat([top.head(10), top.tail(8)]).round(2).to_markdown(index=False), "",
          "Per label: `results/dravnieks_eval.csv`.", ""]
    open(ROOT / "results/dravnieks_eval.md", "w").write("\n".join(md)); print("\n".join(md))
