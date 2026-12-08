"""Phase 7, step 26a: 3D shape descriptors for every molecule in data/clean.csv.
Per molecule: up to N_CONF conformers (RDKit ETKDGv3, random seed fixed, then MMFF94 optimisation; UFF if MMFF has no
parameters), descriptors computed on each conformer and averaged (flexible molecules change shape between conformers).
  shape (23): PMI1-3, NPR1-2, radius of gyration, inertial shape factor, eccentricity, asphericity, spherocity, PBF
              (rdMolDescriptors) + USR (12)
  full3d (~700): shape + WHIM, 3D autocorrelation, RDF, MoRSE (rdMolDescriptors; GETAWAY skipped, slow and unstable)
Writes data/shape3d.npz (gitignored; smiles, shape, full3d, names, n_conf). Molecules that fail to embed get NaN
(imputed later with the training median, like the 2D descriptors).
Usage: python src/shape3d.py [--conf 5] [--jobs 4]"""
import argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed

SHAPE_NAMES = ["PMI1", "PMI2", "PMI3", "NPR1", "NPR2", "RadiusOfGyration", "InertialShapeFactor", "Eccentricity", "Asphericity",
               "SpherocityIndex", "PBF"] + [f"USR{i}" for i in range(12)]

def describe(smiles, n_conf):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, rdMolDescriptors as D
    RDLogger.DisableLog("rdApp.*")
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    p = AllChem.ETKDGv3(); p.randomSeed = 0xC0FFEE; p.pruneRmsThresh = 0.5
    cids = list(AllChem.EmbedMultipleConfs(m, n_conf, p))
    if not cids:
        p.useRandomCoords = True; cids = list(AllChem.EmbedMultipleConfs(m, n_conf, p))
    if not cids: return None, None, 0
    try:
        if AllChem.MMFFHasAllMoleculeParams(m): AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=500)
        else: AllChem.UFFOptimizeMoleculeConfs(m, maxIters=500)
    except Exception:
        pass
    shapes, fulls = [], []
    for c in cids:
        s = [D.CalcPMI1(m, confId=c), D.CalcPMI2(m, confId=c), D.CalcPMI3(m, confId=c), D.CalcNPR1(m, confId=c), D.CalcNPR2(m, confId=c),
             D.CalcRadiusOfGyration(m, confId=c), D.CalcInertialShapeFactor(m, confId=c), D.CalcEccentricity(m, confId=c),
             D.CalcAsphericity(m, confId=c), D.CalcSpherocityIndex(m, confId=c), D.CalcPBF(m, confId=c)]
        s += list(D.GetUSR(m, confId=c)) if m.GetNumAtoms() >= 3 else [np.nan] * 12
        f = s + list(D.CalcWHIM(m, confId=c)) + list(D.CalcAUTOCORR3D(m, confId=c)) + list(D.CalcRDF(m, confId=c)) + list(D.CalcMORSE(m, confId=c))
        shapes.append(s); fulls.append(f)
    return np.nanmean(np.array(shapes, float), 0), np.nanmean(np.array(fulls, float), 0), len(cids)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--conf", type=int, default=5); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    smiles = pd.read_csv("data/clean.csv").smiles.tolist()
    out = Parallel(n_jobs=a.jobs, batch_size=16, verbose=5)(delayed(describe)(s, a.conf) for s in smiles)
    n_full = next(len(f) for _, f, _ in out if f is not None)
    shape = np.array([s if s is not None else [np.nan] * len(SHAPE_NAMES) for s, _, _ in out], np.float32)
    full = np.array([f if f is not None else [np.nan] * n_full for _, f, _ in out], np.float32)
    n_conf = np.array([k for _, _, k in out])
    np.savez_compressed("data/shape3d.npz", smiles=np.array(smiles, dtype=str), shape=shape, full3d=full, shape_names=np.array(SHAPE_NAMES, dtype=str), n_conf=n_conf)
    print(f"{len(smiles)} molecules; failed to embed {int((n_conf == 0).sum())}; mean conformers {n_conf.mean():.1f}; shape {shape.shape}, full3d {full.shape}")
