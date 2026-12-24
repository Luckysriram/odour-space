"""Look up direct ChEBI roles for the submitted structure, independently of the model."""
import json
from pathlib import Path

from rdkit import Chem


_data = json.loads(Path(__file__).with_name("ingredient_roles.json").read_text(encoding="utf8"))
_records = {row["key"]: row for row in _data["entries"]}
_connectivity = {key[:14] for key in _records}


def ingredient_context(smiles: str) -> dict:
    """Use the whole input, including stereochemistry, isotopes and counterions."""
    mol = Chem.MolFromSmiles(smiles)
    key = None
    if mol and mol.GetNumAtoms() and all(atom.GetAtomicNum() for atom in mol.GetAtoms()):
        try:
            key = Chem.MolToInchiKey(mol) or None
        except (RuntimeError, ValueError):
            pass
    row = _records.get(key)
    if row:
        status = "matched"
    elif not key:
        status = "unavailable"
    elif key[:14] in _connectivity:
        status = "related"
    else:
        status = "no_match"
    return {
        "source": _data["source"], "release": _data["release"], "license": _data["license"],
        "status": status, "inchikey": key, "roles": row["roles"] if row else [],
        "record": {
            "name": row["name"], "id": f"CHEBI:{row['id']}",
            "url": f"https://www.ebi.ac.uk/chebi/CHEBI%3A{row['id']}",
        } if row else None,
    }
