"""Demo input adapters. Only explicit name queries use the network."""
from functools import lru_cache
import json
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

from fastapi import HTTPException
from pydantic import BaseModel, Field
from rdkit import Chem


@lru_cache(maxsize=512)
def lookup(name):
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
           + quote(name, safe="") + "/property/SMILES,Title/JSON")
    try:
        with urlopen(url, timeout=6) as response:
            row = json.load(response)["PropertyTable"]["Properties"][0]
        return {"smiles": str(row["SMILES"]), "title": str(row["Title"]), "cid": int(row["CID"])}
    except HTTPError as exc:
        if exc.code == 404:
            raise HTTPException(404, "Name not found. Try another name or use SMILES.") from exc
        raise HTTPException(503, "PubChem is unavailable. Try again later or enter SMILES.") from exc
    except (URLError, TimeoutError, OSError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise HTTPException(503, "Could not read PubChem results. Try again or enter SMILES.") from exc


class Sketch(BaseModel):
    atoms: list[Literal["C", "N", "O", "S", "P", "F", "Cl", "Br", "I"]] = Field(min_length=1, max_length=100)
    bonds: list[tuple[int, int, Literal[1, 2, 3]]] = Field(max_length=200)

    def to_smiles(self):
        mol = Chem.RWMol()
        for symbol in self.atoms:
            mol.AddAtom(Chem.Atom(symbol))
        for a, b, order in self.bonds:
            if (not 0 <= a < len(self.atoms) or not 0 <= b < len(self.atoms)
                    or a == b or mol.GetBondBetweenAtoms(a, b) is not None):
                raise HTTPException(422, "Check the bonds in your drawing.")
            mol.AddBond(a, b, Chem.BondType.values[order])
        if len(Chem.GetMolFrags(mol)) != 1:
            raise HTTPException(422, "Connect all atoms into one molecule.")
        if Chem.SanitizeMol(mol, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
            raise HTTPException(422, "Invalid structure. Check atom valences and bond orders.")
        return Chem.MolToSmiles(mol)
