"""Freeze an external descriptor evaluation cohort using molecular identities only."""
from hashlib import sha256
import json
import pandas as pd
from phase8 import OUT, DATA, catalog
from phase8_panel import panel
from vocab_labels import flat


def reserve(molecules, excluded):
    smiles = molecules.CanonicalSMILES.map(flat).dropna()
    return sorted(set(smiles) - set(excluded))


if __name__ == "__main__":
    molecules = pd.read_csv(DATA / "keller_2016/molecules.csv")
    ids = reserve(molecules, set(catalog().index) | set(panel().index))
    if not ids:
        raise ValueError("No external molecules available")
    manifest = {"source": "Pyrfume keller_2016", "n": len(ids),
                "smiles_sha256": sha256("\n".join(ids).encode()).hexdigest(),
                "task": "descriptor ratings only, higher concentration, mean among subjects who smelled it",
                "metric": "macro Spearman across variable mapped labels",
                "mapping": {"SWEET": "sweet", "FRUIT": "fruity", "FISH": "fishy",
                            "GARLIC": "garlic", "SPICES": "spicy", "SOUR": "sour",
                            "BURNT": "burnt", "WARM": "warm", "MUSKY": "musk",
                            "SWEATY": "sweaty", "WOOD": "woody", "GRASS": "grassy"}}
    path = OUT / "keller_reserve.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Frozen cohort or scoring protocol changed")
    else:
        with path.open("x") as f:
            json.dump(manifest, f, indent=2)
    pd.Series(ids, name="smiles").to_csv(DATA / "keller_reserve.csv", index=False)
    print(len(ids), "reserved for external descriptor evaluation")
