"""Download only the public Pyrfume CSVs used for Phase 8 and check their content."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen


if __name__ == "__main__":
    root = Path("data/external")
    for name, digest in json.loads(Path("results/phase8/inputs.json").read_text()).items():
        dest = root / name
        if dest.exists():
            data = dest.read_bytes()
        else:
            with urlopen("https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/" + name,
                         timeout=60) as response:
                data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected {name} content. Check source version before proceeding.")
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(data)
        print("Verified", name)
