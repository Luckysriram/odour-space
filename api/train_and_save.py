"""Fit the demo model and save everything the API needs to api/model.joblib.
Baseline for now: logistic regression on Morgan counts. Swap for the GNN later.
Usage: python api/train_and_save.py   (run python src/splits.py first)"""
import sys, joblib, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline import featurize
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

df = pd.read_csv("data/clean.csv")
train = pd.read_csv("data/splits/random_s0_train.csv")
labels = [c for c in df.columns if c != "smiles"]
model = OneVsRestClassifier(LogisticRegression(C=0.1, max_iter=2000), n_jobs=-1)
model.fit(featurize(train.smiles), train[labels].values)
space = model.predict_proba(featurize(df.smiles))  # odour-space proxy for neighbour search
joblib.dump({"name": "logreg-morgan-v1", "model": model, "labels": labels,
             "smiles": df.smiles.tolist(), "true": df[labels].values, "space": space}, "api/model.joblib", compress=3)
print("saved api/model.joblib", space.shape)
