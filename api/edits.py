"""Step 35. One local change per molecule, then rank actual model predictions."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from pydantic import BaseModel, Field
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


class EditRequest(BaseModel):
    smiles: str
    more: list[str] = Field(default_factory=list, max_length=3)
    less: list[str] = Field(default_factory=list, max_length=3)
    k: int = Field(default=5, ge=1, le=10)


@dataclass(frozen=True)
class Edit:
    smiles: str
    change: str
    site: int
    similarity: float


FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
MAX_EDITS = 32
# Query atom 0 is retained. Atom 1, when present, is the terminal group being changed.
RULES = [
    ("Add methyl", "[C;X4;!H0]", "C"),
    ("Add methyl", "[cH]", "C"),
    ("Add hydroxyl", "[C;X4;!H0;!$(C~[!#6])]", "O"),
    ("Add hydroxyl", "[cH]", "O"),
    ("Methylate hydroxyl", "[O;H1]-[#6]", "C"),
    ("Remove methyl", "[C;X4]-[CH3]", "remove"),
    ("Remove methyl", "[c]-[CH3]", "remove"),
    ("Remove O-methyl", "[O;X2;H0]-[CH3]", "remove"),
    ("Remove hydroxyl", "[#6]-[OH]", "remove"),
    ("Alcohol to carbonyl", "[C;X4;!H0;!$(C-[!#6;!#8]);!$(C(-O)-O)]-[OH]", "double"),
    ("Carbonyl to alcohol", "[C;X3;!$(C-[!#6])]=[O]", "single"),
]
PATTERNS = [(name, Chem.MolFromSmarts(query), op) for name, query, op in RULES]


def enumerate_edits(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Use one valid structure.")
    if mol.GetNumHeavyAtoms() > 40:
        raise ValueError("Edit search supports up to 40 heavy atoms.")
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() or a.GetAtomMapNum()
           or a.GetSymbol() not in ("C","N","O","F","P","S","Cl","Br","I") for a in mol.GetAtoms()):
        raise ValueError("Use a neutral, unmapped organic structure without radicals.")
    source = Chem.MolToSmiles(mol, isomericSmiles=False)
    # Identical inputs written in different atom orders must highlight the same site.
    mol = Chem.MolFromSmiles(source)
    fp = FP.GetFingerprint(mol)
    unique = {}
    for name, pattern, op in PATTERNS:
        for match in mol.GetSubstructMatches(pattern):
            rw = Chem.RWMol(mol)
            site = match[0]
            if op in ("C", "O"):
                added = rw.AddAtom(Chem.Atom(op))
                rw.AddBond(site, added, Chem.BondType.SINGLE)
                site = added
            elif op == "remove":
                rw.RemoveAtom(match[1])
                site -= int(match[1] < site)
            else:
                bond = rw.GetBondBetweenAtoms(site, match[1])
                bond.SetBondType(Chem.BondType.DOUBLE if op == "double" else Chem.BondType.SINGLE)
            if Chem.SanitizeMol(rw, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                continue
            if any(a.GetNumRadicalElectrons() for a in rw.GetAtoms()):
                continue
            product = Chem.MolToSmiles(rw, isomericSmiles=False)
            if product == source or product in unique or "." in product:
                continue
            # Map the affected atom into the order used by /depict after canonicalization.
            output_order = list(rw.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"])
            similarity = DataStructs.TanimotoSimilarity(fp, FP.GetFingerprint(rw))
            unique[product] = Edit(product, name, output_order.index(site), similarity)
    return sorted(unique.values(), key=lambda e: (-e.similarity, e.smiles))


def directions(labels, more, less):
    more, less = list(dict.fromkeys(more)), list(dict.fromkeys(less))
    if not more and not less:
        raise ValueError("Choose at least one descriptor.")
    if set(more) & set(less):
        raise ValueError("Choose different descriptors for more and less.")
    if not set(more + less).issubset(labels):
        raise ValueError("Unknown descriptor. Choose from the model vocabulary.")
    return more + less, np.array([1]*len(more) + [-1]*len(less))


@lru_cache(maxsize=32)
def score_neighbourhood(model, smiles):
    edits = enumerate_edits(smiles)
    batch = [smiles] + [e.smiles for e in edits[:MAX_EDITS]]
    scores = np.concatenate([model.predict_many(batch[i:i+8]) for i in range(0,len(batch),8)])
    if scores.shape != (len(batch), len(model.labels)) or not np.all((scores >= 0) & (scores <= 1)):
        raise RuntimeError("Invalid model predictions")
    return edits, scores


def directed_edits(model, smiles, more, less, k, confidence=None):
    targets, signs = directions(model.labels, more, less)
    columns = [model.labels.index(label) for label in targets]
    edits, scores = score_neighbourhood(model, smiles)
    values = scores[:,columns].astype(float)
    changes = values[1:] - values[0]
    gains = changes * signs
    # No gain on one target can compensate for a regression on another.
    valid = [i for i,row in enumerate(gains) if np.all(row >= 0.001)]
    rank = sorted(valid, key=lambda i: (-gains[i].mean(), -edits[i].similarity, edits[i].smiles))
    hits = []
    for i in rank[:k]:
        e = edits[i]
        hits.append(dict(smiles=e.smiles, change=e.change, site=e.site,
                         similarity=round(e.similarity,4), score=round(float(gains[i].mean()),6),
                         in_dataset=e.smiles in model.index,
                         confidence=confidence(e.smiles) if confidence else None,
                         after=dict(zip(targets,values[i+1].round(6).tolist())),
                         delta=dict(zip(targets,changes[i].round(6).tolist()))))
    return dict(smiles=smiles, model=model.name, generated=len(edits), scored=len(changes),
                matched=len(valid), before=dict(zip(targets, values[0].round(6).tolist())), candidates=hits)
