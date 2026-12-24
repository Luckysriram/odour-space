"""Build the compact public ChEBI role index used by the offline demo."""
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://ftp.ebi.ac.uk/pub/databases/chebi/archive/rel257/ontology/chebi_core.obo.gz"
SHA = "68bccfe3865a260cd94bbc2ba6f8fabe7175191bee7a1ce7676a8a6e02c03ea3"
ROLES = {"flavouring": 35617, "fragrance": 48318}


def read_source():
    path = ROOT / "data/external/chebi/257.gz"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(SOURCE, timeout=180) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected ChEBI release or incomplete download")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def records(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        block = []
        for line in f:
            if line.startswith("["):
                if block and block[0] == "[Term]":
                    yield "\n".join(block)
                block = []
            block.append(line.rstrip())
        if block and block[0] == "[Term]":
            yield "\n".join(block)


def build(path):
    entries, skipped = [], []
    pattern = re.compile(r'^property_value: chemrof:inchi_key_string "([A-Z]{14}-[A-Z]{10}-[A-Z])" xsd:string$', re.M)
    for term in records(path):
        if "is_obsolete: true" in term:
            continue
        roles = [role for role, code in ROLES.items()
                 if f"\nrelationship: RO:0000087 CHEBI:{code} " in term]
        if not roles:
            continue
        code = int(re.search(r"^id: CHEBI:(\d+)$", term, re.M)[1])
        raw = pattern.search(term)
        if not raw:
            skipped.append(code)
            continue
        entries.append(dict(id=code, name=re.search(r"^name: (.+)$", term, re.M)[1],
                            key=raw[1], roles=roles))
    if not entries or not all(any(role in row["roles"] for row in entries) for role in ROLES):
        raise ValueError("Missing ChEBI roles")
    return dict(source="ChEBI, EMBL-EBI", release=257, url=SOURCE, sha256=SHA,
                license="https://creativecommons.org/licenses/by/4.0/",
                changes="Selected direct flavouring agent and fragrance role records with standard InChIKeys.",
                roles=ROLES, skipped=sorted(skipped),
                entries=sorted(entries, key=lambda row: row["id"]))


if __name__ == "__main__":
    result = build(read_source())
    target = ROOT / "api/ingredient_roles.json"
    target.write_bytes((json.dumps(result, ensure_ascii=False, indent=2)+"\n").encode())
    print(len(result["entries"]), "entries,", len(result["skipped"]), "skipped")
