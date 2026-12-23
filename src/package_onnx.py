"""Create a portable CPU inference archive only for the verified graph."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def package():
    report = ROOT / "results/phase8/onnx.json"
    model = ROOT / "dist/smell-blend.onnx"
    result = json.loads(report.read_text())
    if (result["sha256"] != sha256(model.read_bytes()).hexdigest()
            or result["molecules"] != 492 or result["labels"] != 138 or not result["max_abs_error"] < 1e-3):
        raise ValueError("Run src/verify_onnx.py before packaging")
    output = ROOT / "dist/smell-onnx-cpu.zip"
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        for file in [model, report, "api/__init__.py", "api/onnx_predictor.py", "api/pom_features.py",
                     "api/shape_cache.py", "src/__init__.py", "src/shape3d.py",
                     "predict_onnx.py", "requirements-onnx.txt"]:
            path = ROOT / file
            archive.write(path, path.relative_to(ROOT))
        archive.write(ROOT / "docs/onnx.md", "README.md")
    print(output)


if __name__ == "__main__":
    package()
