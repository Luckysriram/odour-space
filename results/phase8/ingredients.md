# Ingredient references

The demo shows direct [flavouring agent](https://www.ebi.ac.uk/chebi/CHEBI%3A35617) and [fragrance](https://www.ebi.ac.uk/chebi/CHEBI%3A48318) annotations from ChEBI release 257. For example, [vanillin](https://www.ebi.ac.uk/chebi/CHEBI%3A18346) has the flavouring role and [benzaldehyde](https://www.ebi.ac.uk/chebi/CHEBI%3A17169) has both. The live records may change after this release.

These annotations describe recorded roles. They cannot establish safety, permitted uses, concentrations or regulatory approval. An absent annotation leaves actual use unknown.

## Interpreting the lookup

`GET /ingredients?smiles=O%3DCc1ccccc1` returns the same object as the `ingredients` field in `POST /predict`. RDKit generates a Standard InChIKey from the whole submitted structure before the predictor selects a fragment and drops stereochemistry. Standard InChI can normalize some differences, including certain tautomers. No ingredient data enters model scoring.

| Status | Meaning | Catalogue rows |
| --- | --- | ---: |
| `matched` | Full key matches a record. The response includes its roles and link. | 154 |
| `related` | Only the first 14 characters match. Check stereochemistry, isotope or protonation differences. | 48 |
| `no_match` | No matching connectivity in the snapshot. | 4,717 |
| `unavailable` | No usable key could be generated. | 0 |

Counts use the 4,919 stored SMILES in `api/chemprop_assets.npz`. Catalogue structures omit stereochemistry, so a fully specified user input may match where a catalogue entry does not. Only `matched` returns roles.

## Source and reproduction

Adapted from [ChEBI, EMBL-EBI](https://www.ebi.ac.uk/chebi/about), [release 257 core ontology](https://ftp.ebi.ac.uk/pub/databases/chebi/archive/rel257/ontology/chebi_core.obo.gz), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Run `python -m src.build_ingredients` from the repository root. The [builder](../../src/build_ingredients.py) downloads the archive on first use, verifies its SHA-256 digest and writes the [offline index](../../api/ingredient_roles.json). No network request is needed for lookup.

The extract keeps the ID, name, key and selected direct `has role` relationships of non-obsolete terms. It excludes inherited roles and one entry without a key (CHEBI:83163). Of 251 distinct keys, 179 have the flavouring role, 101 have the fragrance role and 29 have both.
