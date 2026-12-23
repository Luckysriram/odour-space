"""Run the exported model directly on one or more SMILES strings."""
import argparse
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from api.onnx_predictor import OnnxPredictor


def canonical(s):
    mol = Chem.MolFromSmiles(s) if s and len(s) < 500 else None
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid SMILES")
    mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
    if mol.GetNumHeavyAtoms() > 100:
        raise ValueError("Molecule too large (max 100 heavy atoms)")
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smiles", nargs="+")
    parser.add_argument("-k", type=int, default=8, help="Number of labels per molecule, up to 138")
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "dist/smell-blend.onnx")
    args = parser.parse_args()
    if not 1 <= args.k <= 138:
        parser.error("k must be between 1 and 138")
    try:
        smiles = [canonical(s) for s in args.smiles]
    except ValueError as error:
        parser.error(str(error))
    model = OnnxPredictor(args.model)
    results = []
    for i in range(0, len(smiles), 16):
        batch = smiles[i:i+16]
        for s, p in zip(batch, model.predict_many(batch)):
            labels = [{"label": model.labels[j], "probability": round(float(p[j]), 6)}
                      for j in (-p).argsort()[:args.k]]
            results.append({"smiles": s, "labels": labels})
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
